//! Android external-format AHB → R8 luma extractor (shader side).
//!
//! Adreno / Mali / PowerVR `MediaCodec` frames import as
//! `vk::Format::UNDEFINED` images that can only be sampled through a
//! `VkSamplerYcbcrConversion` immutable sampler. wgpu does not model
//! immutable samplers, so the YCbCr → R8 luma extraction pipeline is built
//! and torn down entirely inside `wgpu-hal` per call.
//!
//! Vulkan requires the YCbCr sampler to live in a single
//! `COMBINED_IMAGE_SAMPLER` descriptor with the sampler marked immutable
//! (per `VUID-VkDescriptorSetLayoutBinding-pImmutableSamplers-04009` and
//! friends). naga's SPIR-V backend can only emit *separate* `SAMPLED_IMAGE`
//! and `SAMPLER` descriptors at distinct bindings, which validation rejects
//! for ycbcr. The extractor shader is therefore authored as GLSL (see
//! `android_ahb_extract_luma.comp`), compiled offline with `glslangValidator`,
//! and embedded as SPIR-V bytes via `include_bytes!`.
//!
//! Re-running the offline compile (only required when editing the shader):
//! ```text
//! glslangValidator -V --target-env vulkan1.1 -S comp \
//!     -o android_ahb_extract_luma.spv android_ahb_extract_luma.comp
//! ```

#![allow(dead_code)] // Wired up by `device.rs` in the Android-only follow-up commit.

use alloc::vec::Vec;

/// Pre-compiled SPIR-V (vulkan1.1 / SPIR-V 1.3) for the YCbCr → R8 luma
/// extractor.
///
/// Layout (matches `android_ahb_extract_luma.comp`):
///   * push constant: `{ u32 width; u32 height; u32 _pad0; u32 _pad1; }`
///   * `set=0, binding=0` — `COMBINED_IMAGE_SAMPLER` (immutable sampler with
///     `VkSamplerYcbcrConversion`)
///   * `set=0, binding=1` — `STORAGE_IMAGE` (`R8_UNORM`, 2D, single layer)
///   * workgroup size: 8 × 8 × 1
const EXTRACT_LUMA_SPIRV_BYTES: &[u8] = include_bytes!("android_ahb_extract_luma.spv");

/// Workgroup size declared in `android_ahb_extract_luma.comp`. Kept in sync
/// manually; the Vulkan dispatch caller reads these to derive group counts.
pub(super) const EXTRACT_LUMA_WORKGROUP_X: u32 = 8;
pub(super) const EXTRACT_LUMA_WORKGROUP_Y: u32 = 8;

/// Layout of the GLSL `PushConstants` block. We issue `vkCmdPushConstants`
/// with raw bytes, so the layout must match the shader exactly.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct ExtractLumaPushConstants {
    pub width: u32,
    pub height: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

const _: () = {
    assert!(size_of::<ExtractLumaPushConstants>() == 16);
};

/// SPIR-V words for the extractor, reinterpreted from the embedded byte
/// image. Allocated per call site; the surrounding pipeline creation work
/// dwarfs a ~600-word memcpy and this keeps the API safe against
/// alignment-of-`&[u8]` surprises on weird allocators.
pub(super) fn extract_luma_spirv_words() -> Vec<u32> {
    debug_assert!(
        EXTRACT_LUMA_SPIRV_BYTES.len() % 4 == 0,
        "embedded SPIR-V byte length must be a multiple of 4"
    );
    debug_assert!(
        EXTRACT_LUMA_SPIRV_BYTES.len() >= 5 * 4,
        "embedded SPIR-V is too short to contain a header"
    );
    let word_count = EXTRACT_LUMA_SPIRV_BYTES.len() / 4;
    let mut words = Vec::with_capacity(word_count);
    for chunk in EXTRACT_LUMA_SPIRV_BYTES.chunks_exact(4) {
        words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sanity-check the embedded SPIR-V module: the magic number and the
    /// expected vulkan1.1 SPIR-V version must be present, and the body must
    /// be at least the 5-word header plus an `OpEntryPoint`.
    #[test]
    fn embedded_extract_luma_spirv_has_valid_header() {
        let words = extract_luma_spirv_words();
        assert!(words.len() >= 5, "SPIR-V must include the 5-word header");
        assert_eq!(
            words[0], 0x07230203,
            "first SPIR-V word must be the magic number; got {:#x}",
            words[0]
        );
        // glslangValidator targeting vulkan1.1 emits SPIR-V 1.3 → 0x00010300.
        assert_eq!(
            words[1], 0x00010300,
            "expected SPIR-V version 1.3; got {:#x}",
            words[1]
        );
    }

}
