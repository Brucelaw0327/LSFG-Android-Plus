#![allow(unused_crate_dependencies)] // deps are Android-only (cfg(imp))

//! Rust port of `nnapi_postprocess.cpp` / `nnapi_postprocess.hpp`:
//! NPU-only image post-processing built with the Android NNAPI C API.
//!
//! Every enhancement mode is a handcrafted NNAPI graph compiled for a
//! dedicated accelerator device. There is no CPU/GPU fallback: if the NPU
//! cannot compile the graph, `configure` returns false and the processor
//! reports not-ready. The pure graph/quantization logic lives in `logic` and
//! is host-testable; the NNAPI calls live in `imp` (Android only).
//!
//! Quantization convention (mirrors the C++ source exactly):
//!   activations     QUANT8_ASYMM   scale = 1/255, zeroPoint = 0
//!   signed weights  QUANT8_ASYMM   scale = 1/64,  zeroPoint = 128
//!       -> stored byte b represents (b - 128) / 64 in [-2.0, ~1.98]
//!   conv biases     INT32          scale = 1/(255*64)
//!
//! NOTE: the weight scale was changed from 1/128 to 1/64 in the C++ source
//! (see the long comment there): at 1/128 the sharpen center tap (1+amount)
//! was clamped to ~0.99, neutering the effect. We follow the current C++ code.
//!
//! Filter layouts (NNAPI defaults):
//!   CONV_2D        [outC, kH, kW, inC]
//!   DEPTHWISE_2D   [1, kH, kW, C], depth_multiplier = 1

pub mod logic;

pub use logic::{NnapiPostProcessConfig, NpuPreset};

// ---------------------------------------------------------------------------
// Android implementation (NNAPI FFI).
// ---------------------------------------------------------------------------

#[cfg(target_os = "android")]
mod imp {
    use crate::logic::*;
    use std::ffi::c_void;
    use std::ptr;

    // NNAPI C API opaque handles.
    const NO_ERROR: i32 = 0;
    // OperandCode (NeuralNetworksTypes.h).
    const TYPE_INT32: i32 = 1;
    const TYPE_TENSOR_INT32: i32 = 4;
    const TYPE_TENSOR_QUANT8_ASYMM: i32 = 5;
    #[allow(dead_code)]
    const TYPE_BOOL: i32 = 6;
    // OperationCode (NeuralNetworksTypes.h).
    const OP_CONV_2D: i32 = 3;
    const OP_DEPTHWISE_CONV_2D: i32 = 4;
    const OP_RESIZE_BILINEAR: i32 = 23;
    // PreferenceCode (NeuralNetworksTypes.h).
    const PREFER_SUSTAINED_SPEED: i32 = 2;

    // Android log priorities (android/log.h).
    const LOG_INFO: i32 = 4;
    const LOG_WARN: i32 = 5;
    const LOG_ERROR: i32 = 6;
    const LOG_TAG: &str = "lsfg-npu-post";

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ANeuralNetworksOperandType {
        type_: i32,
        dimension_count: u32,
        dimensions: *const u32,
        scale: f32,
        zero_point: i32,
    }

    extern "C" {
        fn ANeuralNetworksModel_create(model: *mut *mut c_void) -> i32;
        fn ANeuralNetworksModel_free(model: *mut c_void);
        fn ANeuralNetworksModel_addOperand(
            model: *mut c_void,
            ty: *const ANeuralNetworksOperandType,
        ) -> i32;
        fn ANeuralNetworksModel_setOperandValue(
            model: *mut c_void,
            index: i32,
            buffer: *const c_void,
            length: usize,
        ) -> i32;
        fn ANeuralNetworksModel_addOperation(
            model: *mut c_void,
            ty: i32,
            input_count: u32,
            inputs: *const u32,
            output_count: u32,
            outputs: *const u32,
        ) -> i32;
        fn ANeuralNetworksModel_identifyInputsAndOutputs(
            model: *mut c_void,
            input_count: u32,
            inputs: *const u32,
            output_count: u32,
            outputs: *const u32,
        ) -> i32;
        fn ANeuralNetworksModel_relaxComputationFloat32toFloat16(
            model: *mut c_void,
            allow: bool,
        ) -> i32;
        fn ANeuralNetworksModel_finish(model: *mut c_void) -> i32;

        fn ANeuralNetworksCompilation_createForDevices(
            model: *mut c_void,
            devices: *const *const c_void,
            num_devices: u32,
            compilation: *mut *mut c_void,
        ) -> i32;
        fn ANeuralNetworksCompilation_setPreference(compilation: *mut c_void, preference: i32) -> i32;
        fn ANeuralNetworksCompilation_finish(compilation: *mut c_void) -> i32;
        fn ANeuralNetworksCompilation_free(compilation: *mut c_void);

        fn ANeuralNetworksBurst_create(compilation: *mut c_void, burst: *mut *mut c_void) -> i32;
        fn ANeuralNetworksBurst_free(burst: *mut c_void);

        fn ANeuralNetworksExecution_create(
            compilation: *mut c_void,
            execution: *mut *mut c_void,
        ) -> i32;
        fn ANeuralNetworksExecution_setInput(
            execution: *mut c_void,
            index: i32,
            ty: *const ANeuralNetworksOperandType,
            buffer: *const c_void,
            length: usize,
        ) -> i32;
        fn ANeuralNetworksExecution_setOutput(
            execution: *mut c_void,
            index: i32,
            ty: *const ANeuralNetworksOperandType,
            buffer: *mut c_void,
            length: usize,
        ) -> i32;
        fn ANeuralNetworksExecution_compute(execution: *mut c_void) -> i32;
        fn ANeuralNetworksExecution_burstCompute(execution: *mut c_void, burst: *mut c_void) -> i32;
        fn ANeuralNetworksExecution_free(execution: *mut c_void);
    }

    fn logi(msg: &str) {
        lsfg_log::ring_log(LOG_TAG, LOG_INFO, msg);
    }
    fn logw(msg: &str) {
        lsfg_log::ring_log(LOG_TAG, LOG_WARN, msg);
    }
    fn loge(msg: &str) {
        lsfg_log::ring_log(LOG_TAG, LOG_ERROR, msg);
    }

    // -----------------------------------------------------------------------
    // Model-building context. Owns all backing storage for constant operands:
    // ANeuralNetworksModel_setOperandValue captures a pointer, so the buffers
    // must outlive the compilation (they live in Builder, which is cleared
    // only after the model/compilation are freed in reset()).
    // -----------------------------------------------------------------------

    #[derive(Default)]
    struct Builder {
        m: *mut c_void,
        next: i32,
        const_u8: Vec<Vec<u8>>,
        const_i32: Vec<Vec<i32>>,
        #[allow(dead_code)]
        scalar_bool: Vec<u8>,
        scalar_int: Vec<i32>,
    }

    impl Builder {
        fn add_operand(&mut self, ty: i32, dims: &[u32], scale: f32, zero_point: i32) -> i32 {
            let op = ANeuralNetworksOperandType {
                type_: ty,
                dimension_count: dims.len() as u32,
                dimensions: if dims.is_empty() { ptr::null() } else { dims.as_ptr() },
                scale,
                zero_point,
            };
            if unsafe { ANeuralNetworksModel_addOperand(self.m, &op) } != NO_ERROR {
                return -1;
            }
            let idx = self.next;
            self.next += 1;
            idx
        }

        fn add_const_quant8(
            &mut self,
            dims: &[u32],
            bytes: Vec<u8>,
            scale: f32,
            zero_point: i32,
        ) -> i32 {
            let idx = self.add_operand(TYPE_TENSOR_QUANT8_ASYMM, dims, scale, zero_point);
            if idx < 0 {
                return -1;
            }
            // Moving a Vec into the outer Vec keeps its heap buffer address
            // stable even when the outer Vec reallocates (same as C++).
            self.const_u8.push(bytes);
            let stored = self.const_u8.last().unwrap();
            if unsafe {
                ANeuralNetworksModel_setOperandValue(
                    self.m,
                    idx,
                    stored.as_ptr() as *const c_void,
                    stored.len(),
                )
            } != NO_ERROR
            {
                return -1;
            }
            idx
        }

        fn add_const_int32_tensor(
            &mut self,
            dims: &[u32],
            values: Vec<i32>,
            scale: f32,
        ) -> i32 {
            let idx = self.add_operand(TYPE_TENSOR_INT32, dims, scale, 0);
            if idx < 0 {
                return -1;
            }
            self.const_i32.push(values);
            let stored = self.const_i32.last().unwrap();
            if unsafe {
                ANeuralNetworksModel_setOperandValue(
                    self.m,
                    idx,
                    stored.as_ptr() as *const c_void,
                    stored.len() * std::mem::size_of::<i32>(),
                )
            } != NO_ERROR
            {
                return -1;
            }
            idx
        }

        fn add_scalar_int(&mut self, v: i32) -> i32 {
            let idx = self.add_operand(TYPE_INT32, &[], 0.0, 0);
            if idx < 0 {
                return -1;
            }
            self.scalar_int.push(v);
            let stored = self.scalar_int.last().unwrap();
            if unsafe {
                ANeuralNetworksModel_setOperandValue(
                    self.m,
                    idx,
                    stored as *const i32 as *const c_void,
                    std::mem::size_of::<i32>(),
                )
            } != NO_ERROR
            {
                return -1;
            }
            idx
        }

        #[allow(dead_code)]
        fn add_scalar_bool(&mut self, v: bool) -> i32 {
            let idx = self.add_operand(TYPE_BOOL, &[], 0.0, 0);
            if idx < 0 {
                return -1;
            }
            self.scalar_bool.push(if v { 1 } else { 0 });
            let stored = self.scalar_bool.last().unwrap();
            if unsafe {
                ANeuralNetworksModel_setOperandValue(
                    self.m,
                    idx,
                    stored as *const u8 as *const c_void,
                    std::mem::size_of::<u8>(),
                )
            } != NO_ERROR
            {
                return -1;
            }
            idx
        }

        #[allow(dead_code)]
        fn add_activation_none(&mut self) -> i32 {
            self.add_scalar_int(0)
        }
    }

    // -----------------------------------------------------------------------
    // Subgraph builders. Return the final activation operand index or -1.
    // -----------------------------------------------------------------------

    // 3-input RESIZE_BILINEAR (core variant since feature level 28).
    fn build_resize(b: &mut Builder, input: i32, tgt_w: u32, tgt_h: u32) -> i32 {
        let out_dims = [1, tgt_h, tgt_w, 4];
        let out_w_idx = b.add_scalar_int(tgt_w as i32);
        let out_h_idx = b.add_scalar_int(tgt_h as i32);
        let out_idx = b.add_operand(TYPE_TENSOR_QUANT8_ASYMM, &out_dims, ACT_SCALE, 0);
        if out_w_idx < 0 || out_h_idx < 0 || out_idx < 0 {
            return -1;
        }
        let ins = [input as u32, out_w_idx as u32, out_h_idx as u32];
        let outs = [out_idx as u32];
        if unsafe {
            ANeuralNetworksModel_addOperation(
                b.m,
                OP_RESIZE_BILINEAR,
                3,
                ins.as_ptr(),
                1,
                outs.as_ptr(),
            )
        } != NO_ERROR
        {
            return -1;
        }
        out_idx
    }

    // Shared DEPTHWISE_CONV_2D builder: filter [1,3,3,4], zero INT32 bias,
    // padding SAME, stride 1, depth multiplier 1, fused NONE.
    fn build_depthwise_conv(
        b: &mut Builder,
        input: i32,
        w: u32,
        h: u32,
        filter_bytes: Vec<u8>,
    ) -> i32 {
        let filter_dims = [1, 3, 3, 4];
        let bias_dims = [4];
        let bias_values = vec![0i32; 4];
        let filter_idx = b.add_const_quant8(&filter_dims, filter_bytes, WEIGHT_SCALE, WEIGHT_ZERO);
        let bias_idx = b.add_const_int32_tensor(&bias_dims, bias_values, WEIGHT_BIAS_SCALE);
        let padding_idx = b.add_scalar_int(1); // SAME
        let stride_w_idx = b.add_scalar_int(1);
        let stride_h_idx = b.add_scalar_int(1);
        let depth_mul_idx = b.add_scalar_int(1);
        let act_idx = b.add_activation_none();
        let out_dims = [1, h, w, 4];
        let out_idx = b.add_operand(TYPE_TENSOR_QUANT8_ASYMM, &out_dims, ACT_SCALE, 0);
        if filter_idx < 0
            || bias_idx < 0
            || padding_idx < 0
            || stride_w_idx < 0
            || stride_h_idx < 0
            || depth_mul_idx < 0
            || act_idx < 0
            || out_idx < 0
        {
            return -1;
        }
        let ins = [
            input as u32,
            filter_idx as u32,
            bias_idx as u32,
            padding_idx as u32,
            stride_w_idx as u32,
            stride_h_idx as u32,
            depth_mul_idx as u32,
            act_idx as u32,
        ];
        let outs = [out_idx as u32];
        if unsafe {
            ANeuralNetworksModel_addOperation(
                b.m,
                OP_DEPTHWISE_CONV_2D,
                8,
                ins.as_ptr(),
                1,
                outs.as_ptr(),
            )
        } != NO_ERROR
        {
            return -1;
        }
        out_idx
    }

    // Shared 1x1 CONV_2D builder: filter [4,1,1,4], INT32 bias vector,
    // padding SAME, stride 1, fused NONE.
    fn build_conv1x1(
        b: &mut Builder,
        input: i32,
        w: u32,
        h: u32,
        filter_bytes: Vec<u8>,
        bias_values: Vec<i32>,
    ) -> i32 {
        let f_dims = [4, 1, 1, 4];
        let bias_dims = [4];
        let f_idx = b.add_const_quant8(&f_dims, filter_bytes, WEIGHT_SCALE, WEIGHT_ZERO);
        let bias_idx = b.add_const_int32_tensor(&bias_dims, bias_values, WEIGHT_BIAS_SCALE);
        let padding_idx = b.add_scalar_int(1);
        let stride_w_idx = b.add_scalar_int(1);
        let stride_h_idx = b.add_scalar_int(1);
        let act_idx = b.add_activation_none();
        let out_dims = [1, h, w, 4];
        let out_idx = b.add_operand(TYPE_TENSOR_QUANT8_ASYMM, &out_dims, ACT_SCALE, 0);
        if f_idx < 0
            || bias_idx < 0
            || padding_idx < 0
            || stride_w_idx < 0
            || stride_h_idx < 0
            || act_idx < 0
            || out_idx < 0
        {
            return -1;
        }
        let ins = [
            input as u32,
            f_idx as u32,
            bias_idx as u32,
            padding_idx as u32,
            stride_w_idx as u32,
            stride_h_idx as u32,
            act_idx as u32,
        ];
        let outs = [out_idx as u32];
        if unsafe {
            ANeuralNetworksModel_addOperation(
                b.m,
                OP_CONV_2D,
                7,
                ins.as_ptr(),
                1,
                outs.as_ptr(),
            )
        } != NO_ERROR
        {
            return -1;
        }
        out_idx
    }

    fn build_sharpen(b: &mut Builder, input: i32, w: u32, h: u32, amount: f32, radius: f32) -> i32 {
        build_depthwise_conv(b, input, w, h, sharpen_filter_bytes(amount, radius))
    }

    fn build_tone_curve(b: &mut Builder, input: i32, w: u32, h: u32, amount: f32) -> i32 {
        // Diagonal gain 1+0.15*amount with a nonzero RGB bias that pulls the
        // midpoint back toward 0.5 (see buildToneCurve in the C++ source).
        let (filter, bias) = tone_curve_params(amount);
        build_conv1x1(b, input, w, h, filter, bias)
    }

    fn build_saturation(b: &mut Builder, input: i32, w: u32, h: u32, amount: f32) -> i32 {
        build_conv1x1(b, input, w, h, color_conv_filter_bytes(amount), vec![0i32; 4])
    }

    fn build_chroma_clean(b: &mut Builder, input: i32, w: u32, h: u32, amount: f32) -> i32 {
        build_depthwise_conv(b, input, w, h, chroma_filter_bytes(amount))
    }

    fn build_graph_for_preset(
        b: &mut Builder,
        input: i32,
        w: u32,
        h: u32,
        c: &NnapiPostProcessConfig,
    ) -> i32 {
        match c.preset {
            NpuPreset::Off => input,
            NpuPreset::Sharpen => build_sharpen(b, input, w, h, c.amount, c.radius),
            NpuPreset::DetailBoost => {
                let s = build_sharpen(b, input, w, h, c.amount * 0.85, c.radius);
                if s < 0 {
                    return -1;
                }
                build_tone_curve(b, s, w, h, c.amount)
            }
            NpuPreset::ChromaClean => build_chroma_clean(b, input, w, h, c.amount),
            NpuPreset::GameCrisp => {
                let s = build_sharpen(
                    b,
                    input,
                    w,
                    h,
                    (c.amount * 1.2).min(1.0),
                    (c.radius * 0.75).max(0.5),
                );
                if s < 0 {
                    return -1;
                }
                build_saturation(b, s, w, h, c.amount * 0.6)
            }
        }
    }

    // -----------------------------------------------------------------------
    // Public processor.
    // -----------------------------------------------------------------------

    pub struct NnapiPostProcessor {
        in_w: u32,
        in_h: u32,
        out_w: u32,
        out_h: u32,
        cfg: NnapiPostProcessConfig,
        builder: Builder,
        model: *mut c_void,
        compilation: *mut c_void,
        burst: *mut c_void,
        input_buf: Vec<u8>,
        output_buf: Vec<u8>,
        input_byte_count: u32,
        output_byte_count: u32,
    }

    impl Default for NnapiPostProcessor {
        fn default() -> Self {
            Self::new()
        }
    }

    impl NnapiPostProcessor {
        pub fn new() -> Self {
            Self {
                in_w: 0,
                in_h: 0,
                out_w: 0,
                out_h: 0,
                cfg: NnapiPostProcessConfig::default(),
                builder: Builder::default(),
                model: ptr::null_mut(),
                compilation: ptr::null_mut(),
                burst: ptr::null_mut(),
                input_buf: Vec::new(),
                output_buf: Vec::new(),
                input_byte_count: 0,
                output_byte_count: 0,
            }
        }

        pub fn ready(&self) -> bool {
            !self.compilation.is_null()
        }

        pub fn output_width(&self) -> u32 {
            self.out_w
        }

        pub fn output_height(&self) -> u32 {
            self.out_h
        }

        pub fn reset(&mut self) {
            if !self.burst.is_null() {
                unsafe { ANeuralNetworksBurst_free(self.burst) };
                self.burst = ptr::null_mut();
            }
            if !self.compilation.is_null() {
                unsafe { ANeuralNetworksCompilation_free(self.compilation) };
                self.compilation = ptr::null_mut();
            }
            if !self.model.is_null() {
                unsafe { ANeuralNetworksModel_free(self.model) };
                self.model = ptr::null_mut();
            }
            self.input_buf = Vec::new();
            self.output_buf = Vec::new();
            self.input_byte_count = 0;
            self.output_byte_count = 0;
            self.in_w = 0;
            self.in_h = 0;
            self.out_w = 0;
            self.out_h = 0;
            self.builder = Builder::default();
            self.cfg = NnapiPostProcessConfig::default();
        }

        pub fn configure(
            &mut self,
            width: u32,
            height: u32,
            config: &NnapiPostProcessConfig,
        ) -> bool {
            let wants_resize = config.upscale_factor == 2;
            let factor: u32 = if wants_resize { 2 } else { 1 };
            let tgt_w = width.wrapping_mul(factor);
            let tgt_h = height.wrapping_mul(factor);
            let wants_enhance = config.preset != NpuPreset::Off;

            // No-op reconfigure: geometry, preset, fp16 are graph-shaping;
            // amount/radius/threshold are baked so any change forces rebuild.
            if self.ready()
                && self.in_w == width
                && self.in_h == height
                && self.out_w == tgt_w
                && self.out_h == tgt_h
                && self.cfg.preset == config.preset
                && self.cfg.upscale_factor == config.upscale_factor
                && (self.cfg.amount - config.amount).abs() < 0.001
                && (self.cfg.radius - config.radius).abs() < 0.001
                && (self.cfg.threshold - config.threshold).abs() < 0.001
                && self.cfg.fp16 == config.fp16
            {
                return true;
            }

            self.reset();
            if width == 0 || height == 0 {
                logw(&format!("configure: invalid size {}x{}", width, height));
                return false;
            }
            if !wants_enhance && !wants_resize {
                // Nothing to do; succeed in a no-graph state (ready() stays
                // false so the render loop skips us).
                logi("configure: preset=OFF upscale=1x; no graph to build");
                self.in_w = width;
                self.in_h = height;
                self.out_w = width;
                self.out_h = height;
                self.cfg = *config;
                return false;
            }

            // Require a dedicated NPU device for any graph, including pure
            // resize. No CPU/GPU fallback by design.
            let devices = lsfg_nnapi_npu::nnapi_accelerator_device_handles();
            if devices.is_empty() {
                logw("configure: no dedicated NNAPI accelerator enumerated; aborting");
                self.reset();
                return false;
            }
            logi(&format!(
                "configure: size={}x{} preset={} upscale={}x amount={:.2} radius={:.2} fp16={} devices={}",
                width,
                height,
                config.preset as i32,
                config.upscale_factor,
                config.amount,
                config.radius,
                config.fp16 as i32,
                devices.len()
            ));

            self.in_w = width;
            self.in_h = height;
            self.out_w = tgt_w;
            self.out_h = tgt_h;
            self.cfg = *config;

            self.input_byte_count = width.wrapping_mul(height).wrapping_mul(4);
            self.output_byte_count = tgt_w.wrapping_mul(tgt_h).wrapping_mul(4);
            self.input_buf = vec![0u8; self.input_byte_count as usize];
            self.output_buf = vec![0u8; self.output_byte_count as usize];

            if unsafe { ANeuralNetworksModel_create(&mut self.model) } != NO_ERROR
                || self.model.is_null()
            {
                loge("configure: ANeuralNetworksModel_create failed");
                self.reset();
                return false;
            }

            self.builder = Builder::default();
            self.builder.m = self.model;

            let in_dims = [1, self.in_h, self.in_w, 4];
            let in_idx = self
                .builder
                .add_operand(TYPE_TENSOR_QUANT8_ASYMM, &in_dims, ACT_SCALE, 0);
            if in_idx < 0 {
                loge("configure: failed to add input operand");
                self.reset();
                return false;
            }

            let mut cursor = in_idx;
            if wants_resize {
                cursor = build_resize(&mut self.builder, cursor, tgt_w, tgt_h);
                if cursor < 0 {
                    loge("configure: buildResize failed");
                    self.reset();
                    return false;
                }
            }

            let post_w = if wants_resize { tgt_w } else { self.in_w };
            let post_h = if wants_resize { tgt_h } else { self.in_h };
            cursor = build_graph_for_preset(&mut self.builder, cursor, post_w, post_h, &self.cfg);
            if cursor < 0 {
                loge(&format!(
                    "configure: buildGraphForPreset(preset={}) failed",
                    self.cfg.preset as i32
                ));
                self.reset();
                return false;
            }

            let model_inputs = [in_idx as u32];
            let model_outputs = [cursor as u32];
            if unsafe {
                ANeuralNetworksModel_identifyInputsAndOutputs(
                    self.model,
                    1,
                    model_inputs.as_ptr(),
                    1,
                    model_outputs.as_ptr(),
                )
            } != NO_ERROR
            {
                loge("configure: identifyInputsAndOutputs failed");
                self.reset();
                return false;
            }

            if self.cfg.fp16 {
                unsafe { ANeuralNetworksModel_relaxComputationFloat32toFloat16(self.model, true) };
            }
            if unsafe { ANeuralNetworksModel_finish(self.model) } != NO_ERROR {
                loge("configure: ANeuralNetworksModel_finish failed — device rejected the graph");
                self.reset();
                return false;
            }

            let devices_ptr = devices.as_ptr() as *const *const c_void;
            let compile_rc = unsafe {
                ANeuralNetworksCompilation_createForDevices(
                    self.model,
                    devices_ptr,
                    devices.len() as u32,
                    &mut self.compilation,
                )
            };
            if compile_rc != NO_ERROR || self.compilation.is_null() {
                loge(&format!(
                    "configure: createForDevices failed rc={} — NPU doesn't support this graph",
                    compile_rc
                ));
                self.reset();
                return false;
            }
            unsafe {
                ANeuralNetworksCompilation_setPreference(self.compilation, PREFER_SUSTAINED_SPEED);
            }
            let finish_rc = unsafe { ANeuralNetworksCompilation_finish(self.compilation) };
            if finish_rc != NO_ERROR {
                loge(&format!("configure: compilation.finish failed rc={}", finish_rc));
                self.reset();
                return false;
            }
            if unsafe { ANeuralNetworksBurst_create(self.compilation, &mut self.burst) } != NO_ERROR {
                self.burst = ptr::null_mut(); // burst is an optimisation
            }
            logi(&format!("configure: graph compiled on NPU, burst={:p}", self.burst));
            true
        }

        pub fn process_rgba8888(
            &mut self,
            src: *const u8,
            src_stride_bytes: u32,
            dst: *mut u8,
            dst_stride_bytes: u32,
        ) -> bool {
            if !self.ready() || src.is_null() || dst.is_null() {
                return false;
            }

            for y in 0..self.in_h {
                let src_off = y.wrapping_mul(src_stride_bytes) as usize;
                let dst_off = y.wrapping_mul(self.in_w).wrapping_mul(4) as usize;
                let row_bytes = self.in_w.wrapping_mul(4) as usize;
                unsafe {
                    ptr::copy_nonoverlapping(
                        src.add(src_off),
                        self.input_buf.as_mut_ptr().add(dst_off),
                        row_bytes,
                    );
                }
            }

            let mut execution: *mut c_void = ptr::null_mut();
            let create_rc = unsafe { ANeuralNetworksExecution_create(self.compilation, &mut execution) };
            if create_rc != NO_ERROR || execution.is_null() {
                loge(&format!(
                    "processRgba8888: Execution_create failed rc={}",
                    create_rc
                ));
                return false;
            }
            let set_in_rc = unsafe {
                ANeuralNetworksExecution_setInput(
                    execution,
                    0,
                    ptr::null(),
                    self.input_buf.as_ptr() as *const c_void,
                    self.input_byte_count as usize,
                )
            };
            let set_out_rc = unsafe {
                ANeuralNetworksExecution_setOutput(
                    execution,
                    0,
                    ptr::null(),
                    self.output_buf.as_mut_ptr() as *mut c_void,
                    self.output_byte_count as usize,
                )
            };
            let mut compute_rc = -1;
            if set_in_rc == NO_ERROR && set_out_rc == NO_ERROR {
                compute_rc = unsafe {
                    if self.burst.is_null() {
                        ANeuralNetworksExecution_compute(execution)
                    } else {
                        ANeuralNetworksExecution_burstCompute(execution, self.burst)
                    }
                };
            }
            unsafe { ANeuralNetworksExecution_free(execution) };
            if set_in_rc != NO_ERROR || set_out_rc != NO_ERROR || compute_rc != NO_ERROR {
                loge(&format!(
                    "processRgba8888: setIn={} setOut={} compute={} (burst={:p})",
                    set_in_rc, set_out_rc, compute_rc, self.burst
                ));
                return false;
            }

            for y in 0..self.out_h {
                let dst_off = y.wrapping_mul(dst_stride_bytes) as usize;
                let src_off = y.wrapping_mul(self.out_w).wrapping_mul(4) as usize;
                let row_bytes = self.out_w.wrapping_mul(4) as usize;
                unsafe {
                    ptr::copy_nonoverlapping(
                        self.output_buf.as_ptr().add(src_off),
                        dst.add(dst_off),
                        row_bytes,
                    );
                }
            }
            true
        }
    }

    impl Drop for NnapiPostProcessor {
        fn drop(&mut self) {
            self.reset();
        }
    }

    // -----------------------------------------------------------------------
    // C ABI (mirrors the C++ class public interface).
    // -----------------------------------------------------------------------

    #[no_mangle]
    pub extern "C" fn lsfg_nnapi_post_create() -> *mut NnapiPostProcessor {
        Box::into_raw(Box::new(NnapiPostProcessor::new()))
    }

    #[no_mangle]
    pub unsafe extern "C" fn lsfg_nnapi_post_destroy(p: *mut NnapiPostProcessor) {
        if !p.is_null() {
            drop(Box::from_raw(p));
        }
    }

    #[no_mangle]
    pub unsafe extern "C" fn lsfg_nnapi_post_configure(
        p: *mut NnapiPostProcessor,
        width: u32,
        height: u32,
        config: *const NnapiPostProcessConfig,
    ) -> i32 {
        let (Some(p), Some(config)) = (p.as_mut(), config.as_ref()) else {
            return 0;
        };
        p.configure(width, height, config) as i32
    }

    #[no_mangle]
    pub unsafe extern "C" fn lsfg_nnapi_post_process_rgba8888(
        p: *mut NnapiPostProcessor,
        src: *const u8,
        src_stride_bytes: u32,
        dst: *mut u8,
        dst_stride_bytes: u32,
    ) -> i32 {
        let Some(p) = p.as_mut() else { return 0 };
        p.process_rgba8888(src, src_stride_bytes, dst, dst_stride_bytes) as i32
    }

    #[no_mangle]
    pub unsafe extern "C" fn lsfg_nnapi_post_reset(p: *mut NnapiPostProcessor) {
        if let Some(p) = p.as_mut() {
            p.reset();
        }
    }

    #[no_mangle]
    pub unsafe extern "C" fn lsfg_nnapi_post_output_width(
        p: *const NnapiPostProcessor,
    ) -> u32 {
        p.as_ref().map_or(0, |p| p.output_width())
    }

    #[no_mangle]
    pub unsafe extern "C" fn lsfg_nnapi_post_output_height(
        p: *const NnapiPostProcessor,
    ) -> u32 {
        p.as_ref().map_or(0, |p| p.output_height())
    }

    #[no_mangle]
    pub unsafe extern "C" fn lsfg_nnapi_post_ready(p: *const NnapiPostProcessor) -> i32 {
        p.as_ref().map_or(0, |p| p.ready() as i32)
    }
}

#[cfg(target_os = "android")]
pub use imp::NnapiPostProcessor;

// ---------------------------------------------------------------------------
// Non-Android: C ABI stubs so host builds/links resolve all symbols. The
// processor never becomes ready here (no NNAPI), so behavior is a no-op.
// ---------------------------------------------------------------------------

#[cfg(not(target_os = "android"))]
mod host_stub {
    use crate::{NnapiPostProcessConfig, NpuPreset};
    use std::ffi::c_void;

    #[no_mangle]
    pub extern "C" fn lsfg_nnapi_post_create() -> *mut c_void {
        std::ptr::null_mut()
    }

    #[no_mangle]
    pub unsafe extern "C" fn lsfg_nnapi_post_destroy(_p: *mut c_void) {}

    #[no_mangle]
    pub unsafe extern "C" fn lsfg_nnapi_post_configure(
        _p: *mut c_void,
        _width: u32,
        _height: u32,
        _config: *const NnapiPostProcessConfig,
    ) -> i32 {
        0
    }

    #[no_mangle]
    pub unsafe extern "C" fn lsfg_nnapi_post_process_rgba8888(
        _p: *mut c_void,
        _src: *const u8,
        _src_stride_bytes: u32,
        _dst: *mut u8,
        _dst_stride_bytes: u32,
    ) -> i32 {
        0
    }

    #[no_mangle]
    pub unsafe extern "C" fn lsfg_nnapi_post_reset(_p: *mut c_void) {}

    #[no_mangle]
    pub unsafe extern "C" fn lsfg_nnapi_post_output_width(_p: *const c_void) -> u32 {
        0
    }

    #[no_mangle]
    pub unsafe extern "C" fn lsfg_nnapi_post_output_height(_p: *const c_void) -> u32 {
        0
    }

    #[no_mangle]
    pub unsafe extern "C" fn lsfg_nnapi_post_ready(_p: *const c_void) -> i32 {
        0
    }

    // Keep the preset type referenced on host builds (trivial sanity check).
    const _: NpuPreset = NpuPreset::Off;
}
