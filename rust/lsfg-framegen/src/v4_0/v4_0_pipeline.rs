//! Port of upstream lsfg-vk 2.1.0 `pipelines/v4_0.cpp` (34 `appendPass`
//! declarations expanded over loops into 365 passes and 367 images).

use std::sync::OnceLock;

use super::signature::{
    ExtentOp, Format, ImageFlag, ImageSignature, PassFlag, PassFlags, PassSignature,
    PipelineSignature, PipelineSignatureBuilder, Resource,
};

macro_rules! vr {
    ($name:literal, $alt:expr) => {
        if $alt {
            concat!($name, ".bwd")
        } else {
            concat!($name, ".fwd")
        }
    };
}

fn img(format: Format) -> ImageSignature {
    ImageSignature::new(format)
}

fn pass(shader: &'static str) -> PassSignature {
    PassSignature::new(shader)
}

const INVALID: Resource = Resource { idx: Some(0), layer: None };

/// Register a single image and append a pass writing to it, mirroring the
/// repeated `registerImage` + `appendPass` pattern in `v4_0.cpp`.
fn register_and_append(
    s: &mut PipelineSignatureBuilder,
    image: ImageSignature,
    shader: &'static str,
    flags: PassFlags,
    inputs: &[Resource],
    dispatch_op: ExtentOp,
) -> usize {
    let idx = s.register_image(image);
    s.append_pass(
        pass(shader)
            .flags(flags)
            .inputs(inputs)
            .outputs(&[Resource::new(idx)])
            .dispatch_op(dispatch_op),
    );
    idx
}

fn gamma_func(
    s: &mut PipelineSignatureBuilder,
    i: u32,
    alt: bool,
    alpha_image_array: &[usize],
    alpha_image_extents: &[ExtentOp],
    gamma_a: &mut Vec<usize>,
    gamma_b: &mut Vec<usize>,
) {
    let dispatch = ExtentOp::from_flow(3, 2);
    let mut extent = alpha_image_extents[(9 - i) as usize].clone();
    let prev = if i == 0 {
        INVALID
    } else {
        Resource::new(*(if alt { &*gamma_b } else { &*gamma_a }).last().unwrap())
    };

    let flipflop0 = register_and_append(
        s,
        img(Format::RGBA8888).extent_op(extent.clone()).count(3),
        vr!("lsfg4.0-gamma0", alt),
        PassFlag::Aggregate
            | PassFlag::TwiceAsWide
            | PassFlag::SkipLeading
            | if alt { PassFlag::Special2 } else { PassFlag::None },
        &[Resource::new(alpha_image_array[(9 - i) as usize]), prev],
        extent.clone() + dispatch.clone(),
    );

    extent += ExtentOp::from_flow(1, 1);

    let flipflop1 = register_and_append(
        s,
        img(Format::RGBA8888).extent_op(extent.clone()).count(4),
        vr!("lsfg4.0-gamma1", alt),
        PassFlag::Aggregate | PassFlag::TwiceAsWide | PassFlag::SkipLeading,
        &[Resource::new(flipflop0)],
        extent.clone() + dispatch.clone(),
    );
    let flipflop2 = register_and_append(
        s,
        img(Format::RGBA8888).extent_op(extent.clone()).count(4),
        vr!("lsfg4.0-gamma2", alt),
        PassFlag::Aggregate | PassFlag::TwiceAsWide | PassFlag::SkipLeading,
        &[Resource::new(flipflop1)],
        extent.clone() + dispatch.clone(),
    );
    let flipflop3 = register_and_append(
        s,
        img(Format::RGBA8888).extent_op(extent.clone()).count(4),
        vr!("lsfg4.0-gamma3", alt),
        PassFlag::Aggregate | PassFlag::TwiceAsWide | PassFlag::SkipLeading,
        &[Resource::new(flipflop2)],
        extent.clone() + dispatch.clone(),
    );
    let flipflop4 = register_and_append(
        s,
        img(Format::RGBA8888).extent_op(extent.clone()).count(4),
        vr!("lsfg4.0-gamma4", alt),
        PassFlag::Aggregate | PassFlag::TwiceAsWide | PassFlag::SkipLeading,
        &[Resource::new(flipflop3)],
        extent.clone() + dispatch.clone(),
    );

    extent = alpha_image_extents[(9 - i) as usize].clone();

    let flipflop5 = register_and_append(
        s,
        img(Format::RGBA8888).extent_op(extent.clone()).count(4),
        vr!("lsfg4.0-gamma5", alt),
        PassFlag::Aggregate | PassFlag::TwiceAsWide | PassFlag::SkipLeading,
        &[Resource::new(flipflop4)],
        extent.clone() + dispatch.clone(),
    );

    let result = register_and_append(
        s,
        img(Format::RG1616).flags(ImageFlag::Pinned).extent_op(extent.clone()),
        vr!("lsfg4.0-gamma6", alt),
        PassFlag::Aggregate | PassFlag::TwiceAsWide | PassFlag::SkipLeading,
        &[Resource::new(flipflop5), prev],
        extent + dispatch,
    );

    if alt {
        gamma_b.push(result);
    } else {
        gamma_a.push(result);
    }
}

fn epsilon_func(
    s: &mut PipelineSignatureBuilder,
    i: u32,
    alt: bool,
    alpha_image_array: &[usize],
    alpha_image_extents: &[ExtentOp],
    epsilon_a: &mut Vec<usize>,
    epsilon_b: &mut Vec<usize>,
) {
    let dispatch = ExtentOp::from_flow(3, 2);
    let mut extent = alpha_image_extents[(9 - i) as usize].clone();
    let prev = if i == 7 {
        INVALID
    } else {
        Resource::new(*(if alt { &*epsilon_b } else { &*epsilon_a }).last().unwrap())
    };
    let special = if i == 7 { PassFlag::Special } else { PassFlag::None };

    let flipflop0 = register_and_append(
        s,
        img(Format::RGBA8888).extent_op(extent.clone()).count(4),
        vr!("lsfg4.0-epsilon0", alt),
        PassFlag::Aggregate
            | PassFlag::TwiceAsWide
            | special
            | if alt { PassFlag::Special2 } else { PassFlag::None },
        &[Resource::new(alpha_image_array[(9 - i) as usize]), prev],
        extent.clone() + dispatch.clone(),
    );

    extent += ExtentOp::from_flow(1, 1);

    let flipflop1 = register_and_append(
        s,
        img(Format::RGBA8888).extent_op(extent.clone()).count(4),
        vr!("lsfg4.0-epsilon1", alt),
        PassFlag::Aggregate | PassFlag::TwiceAsWide,
        &[Resource::new(flipflop0)],
        extent.clone() + dispatch.clone(),
    );
    let flipflop2 = register_and_append(
        s,
        img(Format::RGBA8888).extent_op(extent.clone()).count(4),
        vr!("lsfg4.0-epsilon2", alt),
        PassFlag::Aggregate | PassFlag::TwiceAsWide,
        &[Resource::new(flipflop1)],
        extent.clone() + dispatch.clone(),
    );
    let flipflop3 = register_and_append(
        s,
        img(Format::RGBA8888).extent_op(extent.clone()).count(4),
        vr!("lsfg4.0-epsilon3", alt),
        PassFlag::Aggregate | PassFlag::TwiceAsWide,
        &[Resource::new(flipflop2)],
        extent.clone() + dispatch.clone(),
    );

    extent = alpha_image_extents[(9 - i) as usize].clone();

    let flipflop4 = register_and_append(
        s,
        img(Format::RGBA8888).extent_op(extent.clone()).count(4),
        vr!("lsfg4.0-epsilon4", alt),
        PassFlag::Aggregate | PassFlag::TwiceAsWide,
        &[Resource::new(flipflop3)],
        extent.clone() + dispatch.clone(),
    );

    let result = register_and_append(
        s,
        img(Format::RG1616).extent_op(extent.clone()),
        vr!("lsfg4.0-epsilon5", alt),
        PassFlag::Aggregate | PassFlag::TwiceAsWide | special,
        &[Resource::new(flipflop4), prev],
        extent + dispatch,
    );

    if alt {
        epsilon_b.push(result);
    } else {
        epsilon_a.push(result);
    }
}

fn delta_func(
    s: &mut PipelineSignatureBuilder,
    i: u32,
    alt: bool,
    alpha_image_array: &[usize],
    alpha_image_extents: &[ExtentOp],
    gamma_a: &[usize],
    gamma_b: &[usize],
    epsilon_a: &[usize],
    epsilon_b: &[usize],
    delta_a: &mut Vec<usize>,
    delta_b: &mut Vec<usize>,
) {
    let dispatch = ExtentOp::from_flow(3, 2);
    let mut extent = alpha_image_extents[(9 - i) as usize].clone();

    let gamma_prev = Resource::new(*(if alt { gamma_b } else { gamma_a }).last().unwrap());
    let epsilon_prev = if i <= 7 {
        INVALID
    } else {
        Resource::new(*(if alt { epsilon_b } else { epsilon_a }).last().unwrap())
    };

    let flipflop0 = register_and_append(
        s,
        img(Format::RGBA8888).extent_op(extent.clone()).count(2),
        vr!("lsfg4.0-delta0", alt),
        PassFlag::Aggregate
            | PassFlag::TwiceAsWide
            | PassFlag::SkipLeading
            | if alt { PassFlag::Special2 } else { PassFlag::None },
        &[
            Resource::new(alpha_image_array[(9 - i) as usize]),
            gamma_prev,
            epsilon_prev,
        ],
        extent.clone() + dispatch.clone(),
    );

    extent += ExtentOp::from_flow(1, 1);

    let flipflop1 = register_and_append(
        s,
        img(Format::RGBA8888).extent_op(extent.clone()).count(2),
        vr!("lsfg4.0-delta1", alt),
        PassFlag::Aggregate | PassFlag::TwiceAsWide | PassFlag::SkipLeading,
        &[Resource::new(flipflop0)],
        extent.clone() + dispatch.clone(),
    );
    let flipflop2 = register_and_append(
        s,
        img(Format::RGBA8888).extent_op(extent.clone()).count(2),
        vr!("lsfg4.0-delta2", alt),
        PassFlag::Aggregate | PassFlag::TwiceAsWide | PassFlag::SkipLeading,
        &[Resource::new(flipflop1)],
        extent.clone() + dispatch.clone(),
    );
    let flipflop3 = register_and_append(
        s,
        img(Format::RGBA8888).extent_op(extent.clone()).count(2),
        vr!("lsfg4.0-delta3", alt),
        PassFlag::Aggregate | PassFlag::TwiceAsWide | PassFlag::SkipLeading,
        &[Resource::new(flipflop2)],
        extent.clone() + dispatch.clone(),
    );

    extent = alpha_image_extents[(9 - i) as usize].clone();

    let flipflop4 = register_and_append(
        s,
        img(Format::RGBA8888).extent_op(extent.clone()).count(2),
        vr!("lsfg4.0-delta4", alt),
        PassFlag::Aggregate | PassFlag::TwiceAsWide | PassFlag::SkipLeading,
        &[Resource::new(flipflop3)],
        extent.clone() + dispatch.clone(),
    );

    let delta_prev = if i == 0 {
        INVALID
    } else {
        Resource::new(*(if alt { &*delta_b } else { &*delta_a }).last().unwrap())
    };

    let result = register_and_append(
        s,
        img(Format::R16).extent_op(extent.clone()).count(2),
        vr!("lsfg4.0-delta5", alt),
        PassFlag::Aggregate | PassFlag::TwiceAsWide | PassFlag::SkipLeading,
        &[Resource::new(flipflop4), delta_prev],
        extent + dispatch,
    );

    if alt {
        delta_b.push(result);
    } else {
        delta_a.push(result);
    }
}

/// Build the complete LSFG 4.0 pipeline signature.
///
/// # Panics
/// Panics only if the declarative pipeline violates builder invariants (the
/// upstream `consteval` would fail to compile in that case).
pub fn build_pipeline_signature() -> PipelineSignature {
    try_build_pipeline_signature().expect("v4_0 pipeline signature is valid")
}

/// Fallible variant of [`build_pipeline_signature`].
pub fn try_build_pipeline_signature() -> Result<PipelineSignature, String> {
    let mut s = PipelineSignatureBuilder::new();

    let source_image_array = s.register_image(
        img(Format::RGBA8888)
            .hbd_format([Format::ABGR1010102, Format::RGBA16161616])
            .flags(ImageFlag::Pinned | ImageFlag::ExternalInput | ImageFlag::HbdVariant)
            .count(2),
    );

    let mipmaps_image_array0 = s.register_image(
        img(Format::RGBA8888)
            .flags(ImageFlag::Mipmaps | ImageFlag::Ceiled)
            .extent_op(ExtentOp::new(true))
            .count(7),
    );
    s.append_pass(
        pass("lsfg4.0-mipmaps0")
            .inputs(&[Resource::new(source_image_array)])
            .outputs(&[Resource::new(mipmaps_image_array0)])
            .dispatch_op(ExtentOp::from_flow(63, 6)),
    );

    let mipmaps_image_array1 = s.register_image(
        img(Format::RGBA8888)
            .flags(ImageFlag::Mipmaps | ImageFlag::Ceiled)
            .extent_op(ExtentOp::from_flow(127, 7))
            .count(3),
    );
    s.append_pass(
        pass("lsfg4.0-mipmaps1")
            .inputs(&[Resource::new(mipmaps_image_array0)])
            .outputs(&[Resource::new(mipmaps_image_array1)])
            .dispatch_op(ExtentOp::from_flow(511, 9)),
    );

    let mut alpha_image_array = Vec::with_capacity(10);
    let mut alpha_image_extents = Vec::with_capacity(10);
    let mut alpha_image2: Option<(usize, ExtentOp)> = None;

    for i in 0..10u32 {
        let dispatch = ExtentOp::from_flow(7, 3);
        let mut extent = ExtentOp::from_flow((1u32 << i) - 1, i);
        extent += ExtentOp::from_flow(1, 1);

        let flipflop0 = register_and_append(
            &mut s,
            img(Format::RGBA8888).extent_op(extent.clone()).count(2),
            "lsfg4.0-alpha0",
            PassFlag::Aggregate | PassFlag::SkipTrailing,
            &[
                Resource::new(mipmaps_image_array0),
                Resource::new(mipmaps_image_array1),
            ],
            extent.clone() + dispatch.clone(),
        );
        let flipflop1 = register_and_append(
            &mut s,
            img(Format::RGBA8888).extent_op(extent.clone()).count(2),
            "lsfg4.0-alpha1",
            PassFlag::Aggregate | PassFlag::SkipTrailing,
            &[Resource::new(flipflop0)],
            extent.clone() + dispatch.clone(),
        );
        let flipflop2 = register_and_append(
            &mut s,
            img(Format::RGBA8888)
                .flags(ImageFlag::Pinned)
                .extent_op(extent.clone())
                .count(4),
            "lsfg4.0-alpha2",
            PassFlag::Aggregate | PassFlag::SkipTrailing,
            &[Resource::new(flipflop0), Resource::new(flipflop1)],
            extent.clone() + dispatch.clone(),
        );
        if i == 0 {
            alpha_image2 = Some((flipflop2, extent.clone()));
        }

        extent += ExtentOp::from_flow(1, 1);

        let flipflop3 = register_and_append(
            &mut s,
            img(Format::RGBA8888).extent_op(extent.clone()).count(4),
            "lsfg4.0-alpha3",
            PassFlag::Aggregate | PassFlag::SkipTrailing,
            &[Resource::new(flipflop2)],
            extent.clone() + dispatch.clone(),
        );
        let flipflop4 = register_and_append(
            &mut s,
            img(Format::RGBA8888).extent_op(extent.clone()).count(4),
            "lsfg4.0-alpha4",
            PassFlag::Aggregate | PassFlag::SkipTrailing,
            &[Resource::new(flipflop2), Resource::new(flipflop3)],
            extent.clone() + dispatch.clone(),
        );
        let result = register_and_append(
            &mut s,
            img(Format::RGBA8888)
                .flags(ImageFlag::Pinned)
                .extent_op(extent.clone())
                .count(8),
            "lsfg4.0-alpha5",
            PassFlag::Aggregate | PassFlag::SkipTrailing,
            &[Resource::new(flipflop4)],
            extent.clone() + dispatch,
        );

        alpha_image_array.push(result);
        alpha_image_extents.push(extent);
    }

    let mut dispatch = ExtentOp::from_flow(7, 3);
    let (alpha_image2_idx, alpha_image2_extent) = alpha_image2.unwrap();
    let mut extent = alpha_image2_extent.clone();

    let flipflop0 = register_and_append(
        &mut s,
        img(Format::RGBA8888).extent_op(extent.clone()).count(2),
        "lsfg4.0-beta0",
        PassFlags::NONE,
        &[Resource::new(alpha_image2_idx)],
        extent.clone() + dispatch.clone(),
    );

    let beta_temporal_image = s.register_image(
        img(Format::R16)
            .flags(ImageFlag::Pinned | ImageFlag::ReadBeforeWrite)
            .extent_op(extent.clone())
            .count(1),
    );

    extent += ExtentOp::from_flow(1, 1);

    let flipflop1 = register_and_append(
        &mut s,
        img(Format::RGBA8888).extent_op(extent.clone()).count(2),
        "lsfg4.0-beta1",
        PassFlags::NONE,
        &[Resource::new(flipflop0), Resource::new(beta_temporal_image)],
        extent.clone() + dispatch.clone(),
    );
    let flipflop2 = register_and_append(
        &mut s,
        img(Format::RGBA8888).extent_op(extent.clone()).count(2),
        "lsfg4.0-beta2",
        PassFlags::NONE,
        &[Resource::new(flipflop1)],
        extent.clone() + dispatch.clone(),
    );
    let flipflop3 = register_and_append(
        &mut s,
        img(Format::RGBA8888).extent_op(extent.clone()).count(2),
        "lsfg4.0-beta3",
        PassFlags::NONE,
        &[Resource::new(flipflop2)],
        extent.clone() + dispatch.clone(),
    );

    extent = alpha_image2_extent;

    let beta_image = s.register_image(
        img(Format::R8)
            .flags(ImageFlag::Pinned)
            .extent_op(extent.clone())
            .count(1),
    );
    s.append_pass(
        pass("lsfg4.0-beta4")
            .inputs(&[Resource::new(flipflop3)])
            .outputs(&[Resource::new(beta_image), Resource::new(beta_temporal_image)])
            .dispatch_op(extent + dispatch),
    );

    let mut gamma_a_image_array = Vec::with_capacity(10);
    let mut gamma_b_image_array = Vec::with_capacity(10);
    let mut epsilon_a_image_array = Vec::with_capacity(3);
    let mut epsilon_b_image_array = Vec::with_capacity(3);
    let mut delta_a_image_array = Vec::with_capacity(10);
    let mut delta_b_image_array = Vec::with_capacity(10);

    for i in 0..10u32 {
        gamma_func(
            &mut s,
            i,
            false,
            &alpha_image_array,
            &alpha_image_extents,
            &mut gamma_a_image_array,
            &mut gamma_b_image_array,
        );
        gamma_func(
            &mut s,
            i,
            true,
            &alpha_image_array,
            &alpha_image_extents,
            &mut gamma_a_image_array,
            &mut gamma_b_image_array,
        );

        if i >= 7 {
            epsilon_func(
                &mut s,
                i,
                false,
                &alpha_image_array,
                &alpha_image_extents,
                &mut epsilon_a_image_array,
                &mut epsilon_b_image_array,
            );
            epsilon_func(
                &mut s,
                i,
                true,
                &alpha_image_array,
                &alpha_image_extents,
                &mut epsilon_a_image_array,
                &mut epsilon_b_image_array,
            );
        }

        delta_func(
            &mut s,
            i,
            false,
            &alpha_image_array,
            &alpha_image_extents,
            &gamma_a_image_array,
            &gamma_b_image_array,
            &epsilon_a_image_array,
            &epsilon_b_image_array,
            &mut delta_a_image_array,
            &mut delta_b_image_array,
        );
        delta_func(
            &mut s,
            i,
            true,
            &alpha_image_array,
            &alpha_image_extents,
            &gamma_a_image_array,
            &gamma_b_image_array,
            &epsilon_a_image_array,
            &epsilon_b_image_array,
            &mut delta_a_image_array,
            &mut delta_b_image_array,
        );
    }

    dispatch = ExtentOp::from_flow(15, 4);
    extent = alpha_image_extents[0].clone();

    let intermediary_image_array = s.register_image(
        img(Format::R16).extent_op(extent.clone()).count(2),
    );
    s.append_pass(
        pass("lsfg4.0-prepare")
            .inputs(&[
                Resource::new(*epsilon_a_image_array.last().unwrap()),
                Resource::new(*epsilon_b_image_array.last().unwrap()),
                Resource::new(*delta_a_image_array.last().unwrap()),
                Resource::new(*delta_b_image_array.last().unwrap()),
            ])
            .outputs(&[Resource::new(intermediary_image_array)])
            .dispatch_op(extent + dispatch.clone()),
    );

    s.split();

    extent = ExtentOp::new(false);

    let result = s.register_image(
        img(Format::RGBA8888)
            .hbd_format([Format::ABGR1010102, Format::RGBA16161616])
            .flags(
                ImageFlag::Pinned
                    | ImageFlag::ExternalOutput
                    | ImageFlag::HbdVariant,
            )
            .extent_op(extent.clone())
            .count(1),
    );
    s.append_pass(
        pass("lsfg4.0-generate")
            .flags(PassFlag::HbdVariant)
            .inputs(&[
                Resource::new(source_image_array),
                Resource::new(*gamma_a_image_array.last().unwrap()),
                Resource::new(*gamma_b_image_array.last().unwrap()),
                Resource::new(*epsilon_a_image_array.last().unwrap()),
                Resource::new(*epsilon_b_image_array.last().unwrap()),
                Resource::new(*delta_a_image_array.last().unwrap()),
                Resource::new(*delta_b_image_array.last().unwrap()),
                Resource::new(intermediary_image_array),
                Resource::new(beta_image),
            ])
            .outputs(&[Resource::new(result)])
            .dispatch_op(extent + dispatch),
    );

    s.finalize()
}

static SIGNATURE: OnceLock<PipelineSignature> = OnceLock::new();

/// Cached v4.0 pipeline signature (upstream `v4_0::getPipelineSignature()`).
pub fn get_pipeline_signature() -> &'static PipelineSignature {
    SIGNATURE.get_or_init(build_pipeline_signature)
}

/// Cached descriptor bindings for a shader name (upstream `v4_0::getBindings`).
/// Returns an empty slice if the name is unknown.
pub fn get_bindings(name: &str) -> &'static [u32] {
    get_pipeline_signature()
        .descriptor_map
        .iter()
        .find(|(shader, _)| *shader == name)
        .map(|(_, bindings)| bindings.as_slice())
        .unwrap_or(&[])
}
