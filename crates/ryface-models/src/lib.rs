//! Face models embedded in the ryface binaries.
//!
//! Every model is compiled in with `include_bytes!` and checked against a pinned SHA-256 by
//! the build script. Nothing is downloaded at install or run time. Provenance and licenses:
//! `models/MODELS.md`.

/// A model and where it came from.
#[derive(Debug, Clone, Copy)]
pub struct Model {
    /// Stable identifier, stored next to enrolled templates.
    pub id: &'static str,
    pub bytes: &'static [u8],
    pub license: &'static str,
    pub source: &'static str,
}

static YUNET_BYTES: &[u8] = include_bytes!("../../../models/face_detection_yunet_2023mar.onnx");
static SFACE_BYTES: &[u8] = include_bytes!("../../../models/face_recognition_sface_2021dec.onnx");

/// YuNet face detector (OpenCV Zoo, 2023mar): boxes, five landmarks, scores.
pub static YUNET: Model = Model {
    id: "yunet-2023mar",
    bytes: YUNET_BYTES,
    license: "MIT",
    source: "https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet",
};

/// SFace face recognizer (OpenCV Zoo, 2021dec): 128-d embeddings from 112×112 aligned crops.
pub static SFACE: Model = Model {
    id: "sface-2021dec",
    bytes: SFACE_BYTES,
    license: "Apache-2.0",
    source: "https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface",
};

/// All embedded models.
pub static ALL: &[&Model] = &[&YUNET, &SFACE];
