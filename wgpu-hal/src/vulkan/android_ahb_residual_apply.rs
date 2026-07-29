use std::{mem::size_of, vec::Vec};

pub(super) const APPLY_FEATURE_RESIDUAL_WORKGROUP_X: u32 = 16;
pub(super) const APPLY_FEATURE_RESIDUAL_WORKGROUP_Y: u32 = 16;
pub(super) const APPLY_FEATURE_RESIDUAL_PUSH_CONSTANTS_MAX_SIZE: u32 = 80;
pub(super) const APPLY_FEATURE_RESIDUAL_DESCRIPTOR_SET_CAPACITY: u32 = 64;

const APPLY_FEATURE_RESIDUAL_SPIRV: &[u8] =
    include_bytes!("android_ahb_residual_apply.spv");

#[cfg(any(test, target_os = "android"))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ApplyFeatureResidualDescriptorBindings {
    pub(super) src_view: u64,
    pub(super) feats_buffer: u64,
    pub(super) feats_offset: u64,
    pub(super) feats_range: u64,
    pub(super) q16_lut_buffer: u64,
    pub(super) q16_lut_offset: u64,
    pub(super) q16_lut_range: u64,
}

#[cfg(any(test, target_os = "android"))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ApplyFeatureResidualDescriptorWritePlan {
    pub(super) src_view_changed: bool,
    pub(super) feats_buffer_changed: bool,
    pub(super) q16_lut_buffer_changed: bool,
}

#[cfg(any(test, target_os = "android"))]
pub(super) fn plan_feature_residual_descriptor_writes(
    previous: Option<ApplyFeatureResidualDescriptorBindings>,
    next: ApplyFeatureResidualDescriptorBindings,
) -> ApplyFeatureResidualDescriptorWritePlan {
    let Some(previous) = previous else {
        return ApplyFeatureResidualDescriptorWritePlan {
            src_view_changed: true,
            feats_buffer_changed: true,
            q16_lut_buffer_changed: true,
        };
    };

    ApplyFeatureResidualDescriptorWritePlan {
        src_view_changed: previous.src_view != next.src_view,
        feats_buffer_changed: previous.feats_buffer != next.feats_buffer
            || previous.feats_offset != next.feats_offset
            || previous.feats_range != next.feats_range,
        q16_lut_buffer_changed: previous.q16_lut_buffer != next.q16_lut_buffer
            || previous.q16_lut_offset != next.q16_lut_offset
            || previous.q16_lut_range != next.q16_lut_range,
    }
}

pub(super) fn apply_feature_residual_descriptor_count() -> gpu_descriptor::DescriptorTotalCount {
    let mut descriptor_count = gpu_descriptor::DescriptorTotalCount::default();
    descriptor_count.sampler = 1;
    descriptor_count.sampled_image = 1;
    descriptor_count.storage_buffer = 2;
    descriptor_count
}

pub(super) fn apply_feature_residual_spirv_words() -> Vec<u32> {
    assert_eq!(APPLY_FEATURE_RESIDUAL_SPIRV.len() % size_of::<u32>(), 0);
    APPLY_FEATURE_RESIDUAL_SPIRV
        .chunks_exact(size_of::<u32>())
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{
        apply_feature_residual_descriptor_count, plan_feature_residual_descriptor_writes,
        ApplyFeatureResidualDescriptorBindings, APPLY_FEATURE_RESIDUAL_DESCRIPTOR_SET_CAPACITY,
        APPLY_FEATURE_RESIDUAL_SPIRV,
    };

    #[test]
    fn embedded_android_external_residual_apply_spirv_has_valid_header() {
        assert!(APPLY_FEATURE_RESIDUAL_SPIRV.len() >= 4);
        assert_eq!(
            &APPLY_FEATURE_RESIDUAL_SPIRV[..4],
            &[0x03, 0x02, 0x23, 0x07],
            "expected SPIR-V magic header"
        );
    }

    #[test]
    fn apply_feature_residual_descriptor_count_matches_layout() {
        let descriptor_count = apply_feature_residual_descriptor_count();

        assert_eq!(descriptor_count.sampler, 1);
        assert_eq!(descriptor_count.sampled_image, 1);
        assert_eq!(descriptor_count.storage_buffer, 2);
    }

    #[test]
    fn apply_feature_residual_descriptor_capacity_is_non_zero() {
        assert!(APPLY_FEATURE_RESIDUAL_DESCRIPTOR_SET_CAPACITY > 0);
    }

    #[test]
    fn descriptor_write_plan_updates_everything_without_cached_bindings() {
        let bindings = ApplyFeatureResidualDescriptorBindings {
            src_view: 11,
            feats_buffer: 21,
            feats_offset: 31,
            feats_range: 41,
            q16_lut_buffer: 51,
            q16_lut_offset: 61,
            q16_lut_range: 71,
        };

        let plan = plan_feature_residual_descriptor_writes(None, bindings);

        assert!(plan.src_view_changed);
        assert!(plan.feats_buffer_changed);
        assert!(plan.q16_lut_buffer_changed);
    }

    #[test]
    fn descriptor_write_plan_skips_unchanged_bindings() {
        let bindings = ApplyFeatureResidualDescriptorBindings {
            src_view: 101,
            feats_buffer: 201,
            feats_offset: 301,
            feats_range: 401,
            q16_lut_buffer: 501,
            q16_lut_offset: 601,
            q16_lut_range: 701,
        };

        let plan = plan_feature_residual_descriptor_writes(Some(bindings), bindings);

        assert!(!plan.src_view_changed);
        assert!(!plan.feats_buffer_changed);
        assert!(!plan.q16_lut_buffer_changed);
    }

    #[test]
    fn descriptor_write_plan_updates_only_changed_binding() {
        let previous = ApplyFeatureResidualDescriptorBindings {
            src_view: 1,
            feats_buffer: 2,
            feats_offset: 3,
            feats_range: 4,
            q16_lut_buffer: 5,
            q16_lut_offset: 6,
            q16_lut_range: 7,
        };
        let next = ApplyFeatureResidualDescriptorBindings {
            q16_lut_buffer: 15,
            ..previous
        };

        let plan = plan_feature_residual_descriptor_writes(Some(previous), next);

        assert!(!plan.src_view_changed);
        assert!(!plan.feats_buffer_changed);
        assert!(plan.q16_lut_buffer_changed);
    }

    #[test]
    fn descriptor_write_plan_treats_nonzero_offsets_and_ranges_as_binding_identity() {
        let previous = ApplyFeatureResidualDescriptorBindings {
            src_view: 1,
            feats_buffer: 2,
            feats_offset: 256,
            feats_range: 4096,
            q16_lut_buffer: 3,
            q16_lut_offset: 128,
            q16_lut_range: 1024,
        };

        let feats_offset_plan = plan_feature_residual_descriptor_writes(
            Some(previous),
            ApplyFeatureResidualDescriptorBindings {
                feats_offset: 512,
                ..previous
            },
        );
        assert!(feats_offset_plan.feats_buffer_changed);
        assert!(!feats_offset_plan.q16_lut_buffer_changed);

        let q16_range_plan = plan_feature_residual_descriptor_writes(
            Some(previous),
            ApplyFeatureResidualDescriptorBindings {
                q16_lut_range: 2048,
                ..previous
            },
        );
        assert!(!q16_range_plan.feats_buffer_changed);
        assert!(q16_range_plan.q16_lut_buffer_changed);
    }
}
