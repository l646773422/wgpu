use std::{mem::size_of, vec::Vec};

pub(super) const APPLY_FEATURE_RESIDUAL_WORKGROUP_X: u32 = 16;
pub(super) const APPLY_FEATURE_RESIDUAL_WORKGROUP_Y: u32 = 16;
pub(super) const APPLY_FEATURE_RESIDUAL_PUSH_CONSTANTS_MAX_SIZE: u32 = 80;

const APPLY_FEATURE_RESIDUAL_SPIRV: &[u8] =
    include_bytes!("android_ahb_residual_apply.spv");

pub(super) fn apply_feature_residual_spirv_words() -> Vec<u32> {
    assert_eq!(APPLY_FEATURE_RESIDUAL_SPIRV.len() % size_of::<u32>(), 0);
    APPLY_FEATURE_RESIDUAL_SPIRV
        .chunks_exact(size_of::<u32>())
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::APPLY_FEATURE_RESIDUAL_SPIRV;

    #[test]
    fn embedded_android_external_residual_apply_spirv_has_valid_header() {
        assert!(APPLY_FEATURE_RESIDUAL_SPIRV.len() >= 4);
        assert_eq!(
            &APPLY_FEATURE_RESIDUAL_SPIRV[..4],
            &[0x03, 0x02, 0x23, 0x07],
            "expected SPIR-V magic header"
        );
    }
}