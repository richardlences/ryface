//! Camera layer of ryface: V4L2 discovery and capture through kernel ioctls only
//! (no libv4l, no OpenCV), IR/RGB classification, stable addressing, IR emitter control
//! and lit-frame selection.

pub mod device;
pub mod discover;
pub mod emitter;
pub mod frame;
pub mod lit;
pub mod media;
pub mod stream;
mod sys;

pub use device::{ActiveFormat, Capabilities, Device, FormatInfo, PixelFormat, RoiRect, SizeInfo};
pub use discover::{CameraInfo, NodeKind, Selector, list};
pub use emitter::XuControl;
pub use frame::Frame;
pub use lit::{Illumination, LitSelector};
pub use stream::Stream;

use std::path::{Path, PathBuf};
use std::time::Duration;

/// Errors of the camera layer.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("{path}: {what}")]
    Unsupported { path: PathBuf, what: String },
    #[error("{0}: no frame before the timeout")]
    Timeout(PathBuf),
    #[error("{0}: camera disconnected")]
    Disconnected(PathBuf),
    #[error("{0}: camera privacy shutter is closed")]
    PrivacyShutter(PathBuf),
    #[error("no camera found for selector {0}")]
    NotFound(String),
}

impl Error {
    pub(crate) fn io(path: &Path, source: std::io::Error) -> Self {
        Self::Io {
            path: path.to_path_buf(),
            source,
        }
    }

    /// True when the error means "you may not open this device".
    pub fn is_permission_denied(&self) -> bool {
        matches!(self, Self::Io { source, .. } if source.kind() == std::io::ErrorKind::PermissionDenied)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Options to open a camera for face capture.
#[derive(Debug, Clone)]
pub struct OpenOptions {
    pub selector: Selector,
    pub allow_rgb: bool,
    pub emitter: Vec<XuControl>,
    /// When `emitter` is empty, send the built-in controls of a known camera
    /// ([`emitter::known_for`]). False for `camera.emitter = "none"`.
    pub known_emitter: bool,
    /// Quarter turns clockwise applied to every frame.
    pub rotate: u8,
    pub fps: u32,
}

impl Default for OpenOptions {
    fn default() -> Self {
        Self {
            selector: Selector::Auto,
            allow_rgb: false,
            emitter: Vec::new(),
            known_emitter: true,
            rotate: 0,
            fps: 30,
        }
    }
}

/// An open camera ready to deliver frames.
#[derive(Debug)]
pub struct Camera {
    pub info: CameraInfo,
    stream: Stream,
    lit: LitSelector,
    rotate: u8,
    /// Second frame of a consecutive pair, handed out by the next call.
    pending: Option<(Frame, Illumination)>,
    /// Default UVC 1.5 exposure ROI bounds when supported by the camera.
    roi_bounds: Option<RoiRect>,
    /// Last face exposure ROI sent to the camera (restored to `roi_bounds` on drop).
    last_roi: Option<RoiRect>,
}

impl Camera {
    /// Resolves the selector, negotiates the preferred mode, applies the emitter controls and
    /// starts streaming.
    pub fn open(opts: &OpenOptions) -> Result<Self> {
        let cams = list();
        let info = opts
            .selector
            .resolve(&cams, opts.allow_rgb)
            .cloned()
            .ok_or_else(|| Error::NotFound(format!("{:?}", opts.selector)))?;
        let (pf, w, h) = info.preferred_mode().ok_or_else(|| Error::Unsupported {
            path: info.path.clone(),
            what: "no decodable format".into(),
        })?;
        if media::is_pipeline_driver(&info.driver) {
            media::sensor_for(&info.path)
                .ok_or_else(|| Error::Unsupported {
                    path: info.path.clone(),
                    what: "no sensor linked to this capture node".into(),
                })?
                .prepare()?;
        }
        let dev = Device::open(&info.path)?;
        if dev.privacy_shutter_closed() == Some(true) {
            return Err(Error::PrivacyShutter(info.path));
        }
        let active = dev.set_format(pf, w, h)?;
        dev.set_fps(opts.fps);
        if !opts.emitter.is_empty() {
            emitter::apply(&dev, &opts.emitter)?;
        } else if opts.known_emitter
            && let Some((controls, _)) = emitter::known_for(&info.path)
        {
            // Best effort: a refused built-in value must not make the camera unusable;
            // the liveness check then reports a dark emitter.
            let _ = emitter::apply(&dev, &controls);
        }
        let roi_bounds = dev.default_exposure_roi();
        let stream = Stream::start(dev, active)?;
        Ok(Self {
            info,
            stream,
            lit: LitSelector::new(),
            rotate: opts.rotate,
            pending: None,
            roi_bounds,
            last_roi: None,
        })
    }

    pub fn format(&self) -> ActiveFormat {
        self.stream.format()
    }

    /// Next frame with its illumination class.
    ///
    /// Frames are handed out fresh and in consecutive pairs: when the caller is slower
    /// than the camera (face detection on a laptop CPU takes longer than a frame), the
    /// driver queue is drained and the newest frame is returned together with its
    /// immediate predecessor, older one first. Liveness compares an emitter-lit frame with
    /// the unlit one next to it, so a caller that only ever saw every other frame would
    /// never get a pair (or would lock onto the unlit frames).
    pub fn next(&mut self, timeout: Duration) -> Result<(Frame, Illumination)> {
        if let Some(p) = self.pending.take() {
            return Ok(p);
        }
        let mut newest = self.stream.next_frame(timeout)?;
        let mut before = None;
        while let Some(f) = self.stream.try_frame()? {
            before = Some(std::mem::replace(&mut newest, f));
        }
        let newest = newest.rotated(self.rotate);
        match before.filter(|b| b.sequence.wrapping_add(1) == newest.sequence) {
            Some(b) => {
                let b = b.rotated(self.rotate);
                let ill_b = self.lit.push(b.mean());
                let ill_n = self.lit.push(newest.mean());
                self.pending = Some((newest, ill_n));
                Ok((b, ill_b))
            }
            None => {
                let ill = self.lit.push(newest.mean());
                Ok((newest, ill))
            }
        }
    }

    /// Targets the camera's hardware auto-exposure at the detected face `bbox` (`[x, y, w, h]`
    /// in rotated frame coordinates), when the camera exposes UVC 1.5 ROI controls.
    /// Silently no-ops on cameras without ROI support, and throttles small movements to
    /// avoid jittering the ISP exposure loop.
    pub fn set_face_exposure_roi(&mut self, bbox: [f32; 4], frame_w: u32, frame_h: u32) {
        let Some(bounds) = self.roi_bounds else {
            return;
        };
        let Some(rect) = map_face_roi(bbox, frame_w, frame_h, self.rotate, bounds) else {
            return;
        };
        const DEADBAND: i32 = 16;
        if let Some(prev) = self.last_roi {
            let dl = (rect.left - prev.left).abs();
            let dt = (rect.top - prev.top).abs();
            let dr = ((rect.left + rect.width as i32) - (prev.left + prev.width as i32)).abs();
            let db = ((rect.top + rect.height as i32) - (prev.top + prev.height as i32)).abs();
            if dl <= DEADBAND && dt <= DEADBAND && dr <= DEADBAND && db <= DEADBAND {
                return;
            }
        }
        if self.stream.device().set_exposure_roi(rect).is_ok() {
            self.last_roi = Some(rect);
        }
    }
}

impl Drop for Camera {
    fn drop(&mut self) {
        if self.last_roi.is_some()
            && let Some(def) = self.roi_bounds
        {
            let _ = self.stream.device().set_exposure_roi(def);
        }
    }
}

/// Maps a face `[x, y, w, h]` in rotated frame coordinates back to raw sensor orientation
/// and scales/clamps it into the camera's UVC ROI coordinate bounds.
fn map_face_roi(
    bbox: [f32; 4],
    frame_w: u32,
    frame_h: u32,
    rotate: u8,
    bounds: RoiRect,
) -> Option<RoiRect> {
    if frame_w == 0 || frame_h == 0 || bounds.width == 0 || bounds.height == 0 {
        return None;
    }
    let [x, y, w, h] = bbox;
    if !x.is_finite() || !y.is_finite() || !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0
    {
        return None;
    }
    let (fw, fh) = (frame_w as f32, frame_h as f32);
    let (rx, ry, rw, rh, raw_w, raw_h) = match rotate % 4 {
        0 => (x, y, w, h, fw, fh),
        1 => (y, fw - (x + w), h, w, fh, fw),
        2 => (fw - (x + w), fh - (y + h), w, h, fw, fh),
        _ => (fh - (y + h), x, h, w, fh, fw),
    };
    let sx = bounds.width as f32 / raw_w;
    let sy = bounds.height as f32 / raw_h;
    let x0 = (bounds.left as f32 + rx * sx).round() as i32;
    let y0 = (bounds.top as f32 + ry * sy).round() as i32;
    let x1 = (bounds.left as f32 + (rx + rw) * sx).round() as i32;
    let y1 = (bounds.top as f32 + (ry + rh) * sy).round() as i32;
    let max_x = bounds.left + bounds.width as i32;
    let max_y = bounds.top + bounds.height as i32;
    let left = x0.clamp(bounds.left, max_x - 1);
    let top = y0.clamp(bounds.top, max_y - 1);
    let right = x1.clamp(left + 1, max_x);
    let bottom = y1.clamp(top + 1, max_y);
    Some(RoiRect {
        left,
        top,
        width: (right - left) as u32,
        height: (bottom - top) as u32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_face_roi_handles_scale_clamp_and_rotation() {
        let bounds = RoiRect {
            left: 0,
            top: 0,
            width: 640,
            height: 360,
        };
        assert_eq!(
            map_face_roi([100.0, 50.0, 120.0, 140.0], 640, 360, 0, bounds),
            Some(RoiRect {
                left: 100,
                top: 50,
                width: 120,
                height: 140,
            })
        );
        // Out-of-bounds box clamps cleanly inside sensor bounds.
        assert_eq!(
            map_face_roi([-20.0, 300.0, 100.0, 100.0], 640, 360, 0, bounds),
            Some(RoiRect {
                left: 0,
                top: 300,
                width: 80,
                height: 60,
            })
        );
        // 90° CW rotated frame (360×640) maps back to raw 640×360 sensor coordinates.
        assert_eq!(
            map_face_roi([200.0, 100.0, 100.0, 120.0], 360, 640, 1, bounds),
            Some(RoiRect {
                left: 100,
                top: 60,
                width: 120,
                height: 100,
            })
        );
        // 180° rotated frame.
        assert_eq!(
            map_face_roi([100.0, 50.0, 120.0, 140.0], 640, 360, 2, bounds),
            Some(RoiRect {
                left: 420,
                top: 170,
                width: 120,
                height: 140,
            })
        );
        // 270° CW rotated frame (360×640).
        assert_eq!(
            map_face_roi([50.0, 420.0, 100.0, 120.0], 360, 640, 3, bounds),
            Some(RoiRect {
                left: 100,
                top: 50,
                width: 120,
                height: 100,
            })
        );
        assert_eq!(
            map_face_roi([f32::NAN, 0.0, 10.0, 10.0], 640, 360, 0, bounds),
            None
        );
    }
}
