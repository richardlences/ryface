//! SFace embeddings (same preprocessing as OpenCV's `FaceRecognizerSF::feature`).

use crate::align::ALIGNED_SIZE;
use crate::image::Image;
use crate::{Error, Result, model_err};
use tract_onnx::prelude::*;

const MODEL: &str = "sface";
/// Embedding dimension.
pub const DIM: usize = 128;

pub struct Embedder {
    plan: Arc<TypedRunnableModel>,
}

impl std::fmt::Debug for Embedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Embedder")
    }
}

impl Embedder {
    pub fn new() -> Result<Self> {
        let s = ALIGNED_SIZE as usize;
        let plan = tract_onnx::onnx()
            .model_for_read(&mut std::io::Cursor::new(ryface_models::SFACE.bytes))
            .and_then(|m| m.with_input_fact(0, f32::fact([1, 3, s, s]).into()))
            .and_then(|m| m.into_optimized())
            .and_then(|m| m.into_runnable())
            .map_err(model_err(MODEL))?;
        Ok(Self { plan })
    }

    /// L2-normalised embedding of an aligned 112×112 crop.
    pub fn embed(&self, aligned: &Image) -> Result<Vec<f32>> {
        let s = ALIGNED_SIZE as usize;
        if aligned.width as usize != s || aligned.height as usize != s {
            return Err(Error::Image(format!("aligned crop must be {s}x{s}")));
        }
        let plane = s * s;
        // RGB planes, 0..255 (blobFromImage with swapRB on a BGR crop).
        let mut tensor = Tensor::zero::<f32>(&[1, 3, s, s]).map_err(model_err(MODEL))?;
        {
            let mut view = tensor.try_as_plain_ram_mut().map_err(model_err(MODEL))?;
            let input = view.as_slice_mut::<f32>().map_err(model_err(MODEL))?;
            if aligned.channels == 1 {
                for (d, &v) in input[..plane].iter_mut().zip(&aligned.data) {
                    *d = v as f32;
                }
                input.copy_within(0..plane, plane);
                input.copy_within(0..plane, 2 * plane);
            } else {
                for (o, p) in aligned.data.chunks_exact(3).enumerate() {
                    input[o] = p[0] as f32;
                    input[plane + o] = p[1] as f32;
                    input[2 * plane + o] = p[2] as f32;
                }
            }
        }
        let out = self
            .plan
            .run(tvec!(tensor.into()))
            .map_err(model_err(MODEL))?;
        let view = out[0].try_as_plain_ram().map_err(model_err(MODEL))?;
        let v = view.as_slice::<f32>().map_err(model_err(MODEL))?;
        if v.len() != DIM {
            return Err(Error::Model {
                model: MODEL,
                message: format!("embedding has {} values", v.len()),
            });
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if !norm.is_finite() {
            return Err(Error::Model {
                model: MODEL,
                message: "non-finite embedding output".into(),
            });
        }
        let inv = 1.0 / norm.max(1e-12);
        Ok(v.iter().map(|x| x * inv).collect())
    }
}
