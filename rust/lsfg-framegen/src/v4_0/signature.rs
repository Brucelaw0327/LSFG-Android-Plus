//! Declarative pipeline signature types and builder, ported from upstream
//! lsfg-vk 2.1.0 `signature.hpp`, `signature/helpers.hpp`, `signature/image.hpp`
//! and `signature/pass.hpp`.

use std::ops::{Add, AddAssign, BitAnd, BitOr, BitOrAssign};

/// All supported image formats (Vulkan format enum values).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Format {
    Invalid = 0,
    /// VK_FORMAT_R8G8B8A8_UNORM
    RGBA8888 = 37,
    /// VK_FORMAT_R8_UNORM
    R8 = 9,
    /// VK_FORMAT_A2B10G10R10_UNORM_PACK32
    ABGR1010102 = 64,
    R16 = 76,
    RG1616 = 83,
    /// VK_FORMAT_R16G16B16A16_SFLOAT
    RGBA16161616 = 97,
}

impl Default for Format {
    fn default() -> Self {
        Self::RGBA8888
    }
}

/// All supported image flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ImageFlag {
    None = 0,
    Mipmaps = 1 << 0,
    Pinned = 1 << 1,
    ExternalInput = 1 << 2,
    ExternalOutput = 1 << 3,
    HbdVariant = 1 << 4,
    ReadBeforeWrite = 1 << 5,
    Ceiled = 1 << 6,
}

/// Helper type for operating on [`ImageFlag`]s.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageFlags(pub u32);

impl ImageFlags {
    pub const NONE: Self = Self(0);

    pub const fn new(flag: ImageFlag) -> Self {
        Self(flag as u32)
    }

    pub const fn contains(self, flag: ImageFlag) -> bool {
        (self.0 & flag as u32) != 0
    }

    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl From<ImageFlag> for ImageFlags {
    fn from(flag: ImageFlag) -> Self {
        Self::new(flag)
    }
}

impl BitOr<ImageFlag> for ImageFlag {
    type Output = ImageFlags;
    fn bitor(self, rhs: ImageFlag) -> ImageFlags {
        ImageFlags(self as u32 | rhs as u32)
    }
}

impl BitOr<ImageFlag> for ImageFlags {
    type Output = ImageFlags;
    fn bitor(self, rhs: ImageFlag) -> ImageFlags {
        ImageFlags(self.0 | rhs as u32)
    }
}

impl BitAnd<ImageFlag> for ImageFlags {
    type Output = ImageFlags;
    fn bitand(self, rhs: ImageFlag) -> ImageFlags {
        ImageFlags(self.0 & rhs as u32)
    }
}

impl BitAnd<ImageFlags> for ImageFlags {
    type Output = ImageFlags;
    fn bitand(self, rhs: ImageFlags) -> ImageFlags {
        ImageFlags(self.0 & rhs.0)
    }
}

/// Sequence of operations to apply to the base extent.
///
/// `flow` selects whether the base extent is the flow-scaled extent; `operations`
/// are `(add, shift)` pairs applied in sequence. Mirrors upstream `ExtentOp`,
/// whose `operator+` / `operator+=` append the right-hand operations while
/// keeping the left-hand `flow` value.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExtentOp {
    pub flow: bool,
    pub operations: Vec<(u32, u32)>,
}

impl ExtentOp {
    /// No operations and no flow scaling.
    pub fn new(flow: bool) -> Self {
        Self { flow, operations: Vec::new() }
    }

    /// A single operation with explicit flow flag.
    pub fn op(flow: bool, add: u32, shift: u32) -> Self {
        Self { flow, operations: vec![(add, shift)] }
    }

    /// A single operation starting from the flow base extent.
    pub fn from_flow(add: u32, shift: u32) -> Self {
        Self::op(true, add, shift)
    }
}

impl Add for ExtentOp {
    type Output = Self;
    fn add(mut self, other: Self) -> Self {
        self += other;
        self
    }
}

impl AddAssign for ExtentOp {
    fn add_assign(&mut self, other: Self) {
        self.operations.extend(other.operations);
    }
}

/// Signature for an image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageSignature {
    pub format: Format,
    pub hbd_format: Vec<Format>,
    pub flags: ImageFlags,
    pub extent_op: ExtentOp,
    pub count: u32,
    /// Lifetime `[write_stage, last_read_stage]`, set by [`PipelineSignatureBuilder::finalize`].
    pub lifetime: (usize, usize),
}

impl Default for ImageSignature {
    fn default() -> Self {
        Self {
            format: Format::RGBA8888,
            hbd_format: vec![Format::RGBA16161616],
            flags: ImageFlags::NONE,
            extent_op: ExtentOp::default(),
            count: 1,
            lifetime: (0, 0),
        }
    }
}

impl ImageSignature {
    pub fn new(format: Format) -> Self {
        Self { format, ..Default::default() }
    }

    pub fn hbd_format(mut self, formats: impl Into<Vec<Format>>) -> Self {
        self.hbd_format = formats.into();
        self
    }

    pub fn flags(mut self, flags: impl Into<ImageFlags>) -> Self {
        self.flags = flags.into();
        self
    }

    pub fn extent_op(mut self, op: ExtentOp) -> Self {
        self.extent_op = op;
        self
    }

    pub fn count(mut self, count: u32) -> Self {
        self.count = count;
        self
    }
}

/// All supported pass flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum PassFlag {
    None = 0,
    Aggregate = 1 << 0,
    Special = 1 << 1,
    HbdVariant = 1 << 2,
    TwiceAsWide = 1 << 3,
    SkipLeading = 1 << 4,
    SkipTrailing = 1 << 5,
    Special2 = 1 << 6,
}

/// Helper type for operating on [`PassFlag`]s.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassFlags(pub u32);

impl PassFlags {
    pub const NONE: Self = Self(0);

    pub const fn new(flag: PassFlag) -> Self {
        Self(flag as u32)
    }

    pub const fn contains(self, flag: PassFlag) -> bool {
        (self.0 & flag as u32) != 0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl From<PassFlag> for PassFlags {
    fn from(flag: PassFlag) -> Self {
        Self::new(flag)
    }
}

impl BitOr<PassFlag> for PassFlag {
    type Output = PassFlags;
    fn bitor(self, rhs: PassFlag) -> PassFlags {
        PassFlags(self as u32 | rhs as u32)
    }
}

impl BitOr<PassFlag> for PassFlags {
    type Output = PassFlags;
    fn bitor(self, rhs: PassFlag) -> PassFlags {
        PassFlags(self.0 | rhs as u32)
    }
}

impl BitOrAssign<PassFlag> for PassFlags {
    fn bitor_assign(&mut self, rhs: PassFlag) {
        self.0 |= rhs as u32;
    }
}

impl BitAnd<PassFlag> for PassFlags {
    type Output = PassFlags;
    fn bitand(self, rhs: PassFlag) -> PassFlags {
        PassFlags(self.0 & rhs as u32)
    }
}

/// A pointer to an image, or a specific layer inside that image.
///
/// Upstream `Resource` defaults to `idx = Some(0)`; `idx == Some(0)` is used as
/// the "invalid"/no-resource sentinel and skipped during descriptor lookup and
/// dependency checks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Resource {
    pub idx: Option<usize>,
    pub layer: Option<u32>,
}

impl Resource {
    pub fn new(idx: usize) -> Self {
        Self { idx: Some(idx), layer: None }
    }

    pub fn with_layer(idx: usize, layer: u32) -> Self {
        Self { idx: Some(idx), layer: Some(layer) }
    }

    /// Upstream `Resource{}` sentinel (image 0, no layer).
    pub fn invalid() -> Self {
        Self::default()
    }
}

/// Signature of a shader pass.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PassSignature {
    pub shader: &'static str,
    pub flags: PassFlags,
    pub inputs: Vec<Resource>,
    pub outputs: Vec<Resource>,
    pub dispatch_op: ExtentOp,
}

impl PassSignature {
    pub fn new(shader: &'static str) -> Self {
        Self { shader, ..Default::default() }
    }

    pub fn flags(mut self, flags: impl Into<PassFlags>) -> Self {
        self.flags = flags.into();
        self
    }

    pub fn inputs(mut self, inputs: &[Resource]) -> Self {
        self.inputs = inputs.to_vec();
        self
    }

    pub fn outputs(mut self, outputs: &[Resource]) -> Self {
        self.outputs = outputs.to_vec();
        self
    }

    pub fn dispatch_op(mut self, op: ExtentOp) -> Self {
        self.dispatch_op = op;
        self
    }
}

/// Type of a descriptor set binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindingType {
    SampledImage,
    StorageImage,
}

/// Signature of a descriptor set binding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BindingSignature {
    pub ty: BindingType,
    pub resources: Vec<usize>,
}

/// Signature of a pipeline stage.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StageSignature {
    pub passes: Vec<usize>,
}

/// Signature of a compute pipeline.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PipelineSignature {
    /// Shader names used by the pipeline, plus whether an HBD variant exists.
    pub shaders: Vec<(&'static str, bool)>,
    pub images: Vec<ImageSignature>,
    pub descriptors: Vec<BindingSignature>,
    pub descriptor_map: Vec<(&'static str, Vec<u32>)>,
    pub passes: Vec<PassSignature>,
    pub stages: Vec<StageSignature>,
    pub split_indices: Vec<usize>,
}

#[derive(Clone, Debug)]
struct ShaderInfo {
    id: &'static str,
    has_hbd_variant: bool,
    sampled_image_bindings: Vec<Vec<usize>>,
    storage_image_bindings: Vec<Vec<usize>>,
    storage_descriptors: Vec<u32>,
}

/// Builder for a [`PipelineSignature`], matching upstream
/// `lsfgvk::PipelineSignatureBuilder`.
#[derive(Clone, Debug, Default)]
pub struct PipelineSignatureBuilder {
    images: Vec<ImageSignature>,
    passes: Vec<PassSignature>,
    split_indices: Vec<usize>,
}

impl PipelineSignatureBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register an image and return its handle.
    pub fn register_image(&mut self, image: ImageSignature) -> usize {
        self.images.push(image);
        self.images.len() - 1
    }

    /// Append a pass and return its handle.
    pub fn append_pass(&mut self, pass: PassSignature) -> usize {
        self.passes.push(pass);
        self.passes.len() - 1
    }

    /// Split the command buffer at the current pass count.
    pub fn split(&mut self) {
        self.split_indices.push(self.passes.len());
    }

    /// Compute the pipeline signature.
    ///
    /// # Errors
    /// Returns a description string on invalid pass/image configurations,
    /// matching upstream `throw` messages.
    pub fn finalize(mut self) -> Result<PipelineSignature, String> {
        let mut s = PipelineSignature::default();
        let mut shader_infos: Vec<ShaderInfo> = Vec::with_capacity(64);

        // Populate shader map with empty bindings.
        for pass in &self.passes {
            let found = shader_infos.iter().position(|shader| shader.id == pass.shader);
            let first_occurrence = found.is_none();
            let is_aggregate = pass.flags.contains(PassFlag::Aggregate);

            let shader_idx = match found {
                Some(idx) => idx,
                None => {
                    shader_infos.push(ShaderInfo {
                        id: pass.shader,
                        has_hbd_variant: pass.flags.contains(PassFlag::HbdVariant),
                        sampled_image_bindings: vec![Vec::new(); pass.inputs.len()],
                        storage_image_bindings: vec![Vec::new(); pass.outputs.len()],
                        storage_descriptors: Vec::new(),
                    });
                    shader_infos.len() - 1
                }
            };

            // Ensure consistent usage across invocations.
            if !first_occurrence && !is_aggregate {
                return Err(format!(
                    "Shader \"{}\" is used by multiple passes but does not have the Aggregate flag set",
                    pass.shader
                ));
            }
            let shader = &mut shader_infos[shader_idx];
            if shader.sampled_image_bindings.len() != pass.inputs.len() {
                return Err(format!(
                    "Shader \"{}\" has inconsistent read counts across passes",
                    pass.shader
                ));
            }
            if shader.storage_image_bindings.len() != pass.outputs.len() {
                return Err(format!(
                    "Shader \"{}\" has inconsistent write counts across passes",
                    pass.shader
                ));
            }

            // Collect all resources read by this shader.
            for (i, resource) in pass.inputs.iter().enumerate() {
                if let Some(idx) = resource.idx {
                    shader.sampled_image_bindings[i].push(idx);
                }
            }

            // Collect all used resources written by this shader.
            for (i, resource) in pass.outputs.iter().enumerate() {
                if let Some(idx) = resource.idx {
                    let image = &self.images[idx];
                    if is_aggregate
                        && image.flags.contains(ImageFlag::Mipmaps)
                        && resource.layer.is_none()
                    {
                        return Err(format!(
                            "Pass \"{}\" has Aggregate flag but fully writes to an image with Mipmaps flag",
                            pass.shader
                        ));
                    }
                    shader.storage_image_bindings[i].push(idx);
                }
            }
        }

        // Create descriptors for all resources.
        for (i, image) in self.images.iter().enumerate() {
            if image.flags.contains(ImageFlag::ExternalInput) {
                s.descriptors.push(BindingSignature {
                    ty: BindingType::SampledImage,
                    resources: vec![i],
                });
            }
        }
        for shader in &mut shader_infos {
            for resources in &shader.storage_image_bindings {
                s.descriptors.push(BindingSignature {
                    ty: BindingType::StorageImage,
                    resources: resources.clone(),
                });

                let idx = s.descriptors.len() - 1 + 4;
                shader.storage_descriptors.push(idx as u32);

                // Skip sampled image bindings for external outputs.
                if let Some(&first) = resources.first() {
                    let image = &self.images[first];
                    if image.flags.contains(ImageFlag::ExternalOutput) {
                        continue;
                    }
                }

                s.descriptors.push(BindingSignature {
                    ty: BindingType::SampledImage,
                    resources: resources.clone(),
                });
            }
        }

        // Map descriptors to shaders.
        for shader in &shader_infos {
            let mut bindings = Vec::new();

            for resources in &shader.sampled_image_bindings {
                let found = s.descriptors.iter().position(|desc| {
                    for &idx in resources {
                        if idx == 0 {
                            continue;
                        }
                        if !desc.resources.contains(&idx) {
                            return false;
                        }
                    }
                    desc.ty == BindingType::SampledImage
                });
                match found {
                    Some(idx) => bindings.push((idx + 4) as u32),
                    None => return Err("Unable to find sampled image descriptor".to_owned()),
                }
            }

            bindings.extend_from_slice(&shader.storage_descriptors);
            s.descriptor_map.push((shader.id, bindings));
        }

        // Calculate pipeline stages by reordering passes with dependencies as constraints.
        let mut written_images: Vec<usize> = self
            .images
            .iter()
            .enumerate()
            .filter(|(_, image)| {
                image.flags.contains(ImageFlag::ExternalInput)
                    || image.flags.contains(ImageFlag::ReadBeforeWrite)
            })
            .map(|(i, _)| i)
            .collect();

        let mut remaining_passes: Vec<usize> = (0..self.passes.len()).collect();
        let mut current_stage_index = 0usize;
        let mut current_stage_bounds = (
            0usize,
            if self.split_indices.is_empty() {
                self.passes.len()
            } else {
                self.split_indices[0]
            },
        );

        while !remaining_passes.is_empty() {
            // Find all passes that may be executed next.
            let mut valid_passes = Vec::new();
            for &pass_idx in &remaining_passes {
                if pass_idx < current_stage_bounds.0 || pass_idx >= current_stage_bounds.1 {
                    continue; // Skip passes that are not in the current stage
                }

                let pass = &self.passes[pass_idx];
                let mut is_valid = true;
                for image in &pass.inputs {
                    if let Some(idx) = image.idx {
                        if !written_images.contains(&idx) {
                            is_valid = false;
                            break;
                        }
                    }
                }
                if is_valid {
                    valid_passes.push(pass_idx);
                }
            }

            // If no valid pass exists in the current stage, move on to the next stage.
            if valid_passes.is_empty() && current_stage_index < self.split_indices.len() {
                current_stage_index += 1;
                current_stage_bounds = (
                    current_stage_bounds.1,
                    if current_stage_index < self.split_indices.len() {
                        self.split_indices[current_stage_index]
                    } else {
                        self.passes.len()
                    },
                );
                s.split_indices.push(s.stages.len());
                continue;
            }
            if valid_passes.is_empty() {
                return Err("Unable to resolve pass dependencies".to_owned());
            }

            // Sort valid passes by shader name (stable insertion sort, same as upstream).
            valid_passes.sort_by(|&a, &b| self.passes[a].shader.cmp(self.passes[b].shader));

            // Merge passes into execution step.
            let mut current_stage = StageSignature::default();
            for pass_idx in valid_passes {
                let pass = &self.passes[pass_idx];
                for resource in &pass.outputs {
                    if let Some(idx) = resource.idx {
                        written_images.push(idx);
                    }
                }
                current_stage.passes.push(pass_idx);
                remaining_passes.retain(|&p| p != pass_idx);
            }
            s.stages.push(current_stage);
        }

        // Calculate usage timeline for each image.
        for i in 0..self.images.len() {
            let image = &mut self.images[i];
            if image.flags.contains(ImageFlag::Pinned) {
                continue;
            }

            let mut write_index: Option<usize> = None;
            let mut read_index: Option<usize> = None;

            // Find the first stage that writes to the image and last stage that reads from it.
            for (j, stage) in s.stages.iter().enumerate() {
                for &pass_idx in &stage.passes {
                    let pass = &self.passes[pass_idx];
                    let is_read = pass
                        .inputs
                        .iter()
                        .any(|resource| resource.idx == Some(i));
                    let is_written = pass
                        .outputs
                        .iter()
                        .any(|resource| resource.idx == Some(i));

                    if write_index.is_some() && is_written {
                        return Err(format!("Image {i} is written by multiple passes"));
                    }
                    if is_written && is_read {
                        return Err(format!("Image {i} is read & write in the same pass"));
                    }
                    if is_written {
                        write_index = Some(j);
                    }
                    if is_read {
                        read_index = Some(read_index.unwrap_or(0).max(j));
                    }
                }
            }

            let Some(write) = write_index else {
                return Err(format!("Image {i} is not written to by any pass"));
            };
            let Some(read) = read_index else {
                return Err(format!("Image {i} is not read from by any pass"));
            };
            image.lifetime = (write, read);
        }

        // Copy remaining resources into signature.
        s.shaders = shader_infos
            .iter()
            .map(|shader| (shader.id, shader.has_hbd_variant))
            .collect();
        s.images = self.images;
        s.passes = self.passes;
        Ok(s)
    }
}
