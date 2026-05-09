use std::{mem::size_of, vec::Vec};

pub(super) const APPLY_FEATURE_RESIDUAL_WORKGROUP_X: u32 = 16;
pub(super) const APPLY_FEATURE_RESIDUAL_WORKGROUP_Y: u32 = 16;
pub(super) const APPLY_FEATURE_RESIDUAL_PUSH_CONSTANTS_MAX_SIZE: u32 = 80;
pub(super) const APPLY_FEATURE_RESIDUAL_DESCRIPTOR_SET_CAPACITY: u32 = 64;

const APPLY_FEATURE_RESIDUAL_SPIRV: &[u8] =
    include_bytes!("android_ahb_residual_apply.spv");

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
    use super::{apply_feature_residual_descriptor_count, APPLY_FEATURE_RESIDUAL_SPIRV};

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
}