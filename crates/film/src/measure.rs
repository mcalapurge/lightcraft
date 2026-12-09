//! What belongs to the scan rather than the film, measured once on the whole image: the film base
//! and each channel's black and white point, and a mid-tone balance that makes the scene average
//! grey. A host stores the result with the photo's settings, so every render of it (a draft, a
//! zoomed window, a full-size export) converts with the same numbers.
//!
//! The film base is read from the film's unexposed edge where the scan shows one
//! ([`crate::edge`]), and estimated from the brightest samples of the picture otherwise.

use crate::edge::{self, FilmEdge, Region, Scan};
use crate::{Analysis, Converter, Encoding, Params, Tone, ValueHistogram, color};

/// How a scan is measured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeasureOptions {
    /// Fraction of each edge left out (film holder, sprocket holes, the border itself), 0..0.45.
    pub border: f32,
    /// Share of the brightest samples that may lie above the film base (dust, hot pixels).
    pub base_clip: f32,
    /// Shares of samples allowed beyond black and white.
    pub black_clip: f32,
    pub white_clip: f32,
    /// Bring each channel's median to the common one with a per-channel gamma (a grey scene
    /// average). Off: the black and white points are neutral and the scene keeps its own colour.
    pub neutral: bool,
    /// At most this many pixels are sampled (a regular grid over the image).
    pub max_samples: usize,
    /// Look for the film base on the film's unexposed edge ([`crate::edge`]) before estimating it
    /// from the brightest samples. Off: the estimate alone, as before the search existed.
    pub find_edge: bool,
    /// The picture: the part of the scan measured (a crop), normalised; [`Region::UNIT`] for the
    /// whole scan. The film edge is looked for in the whole scan, so a crop drawn inside the frame
    /// still finds it. Not finite or empty reads as the whole scan.
    pub picture: Region,
}

impl Default for MeasureOptions {
    fn default() -> Self {
        Self {
            border: 0.08,
            base_clip: 0.001,
            black_clip: 0.003,
            white_clip: 0.003,
            neutral: true,
            max_samples: 1_000_000,
            find_edge: true,
            picture: Region::UNIT,
        }
    }
}

/// A measured scan: scan values in linear light, 0..1, per channel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Measurement {
    /// The film base: the unexposed film, scene black.
    pub base: [f32; 3],
    /// The brightest value that still counts as exposed (the positive's black).
    pub black: [f32; 3],
    /// The densest value (the positive's white).
    pub white: [f32; 3],
    /// Per-channel mid-tone gammas that neutralise the scene average (1 = none).
    pub balance: [f32; 3],
}

impl Measurement {
    /// The levels of this measurement for linear samples; with a `base` picked from the border,
    /// that base is black and the measured white point still applies. `None` when a channel has
    /// no range left between black and white.
    pub fn analysis(&self, base: Option<[f32; 3]>) -> Option<Analysis> {
        match base {
            Some(b) => Analysis::from_scan_values(b, b, self.white, Encoding::Linear),
            None => Analysis::from_scan_values(self.base, self.black, self.white, Encoding::Linear),
        }
    }
}

/// [`measure_scan`]'s result: the measurement, where its film base came from and what was measured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Measured {
    pub measurement: Measurement,
    /// The film edge the base was read from; `None` when the base is estimated from the picture.
    pub edge: Option<FilmEdge>,
    /// The part of the scan the levels were measured in, normalised: the picture less its border,
    /// or, on a whole scan whose film edge outlines the frame, the frame less its border.
    pub area: Region,
}

/// Smallest part of a whole scan the film edge found must outline before the levels are measured
/// inside that outline (a camera scan in a holder: the frame, without the holder).
const MIN_FRAME_AREA: f64 = 0.2;
/// Long edge, in samples, of the grid the picture's clearest part is read on.
const CLEAR_EDGE: usize = 512;
/// Fewest usable samples the search for the film edge needs from the picture.
const MIN_CLEAR_SAMPLES: usize = 64;

/// Measures a `w × h` scan of linear samples (row-major, 0..1 per channel).
pub fn measure(pixels: &[[f32; 3]], w: usize, h: usize, o: &MeasureOptions) -> Result<Measurement, String> {
    measure_scan(pixels, w, h, o).map(|m| m.measurement)
}

/// Whole pixels of `r` (normalised) on a `w × h` scan, as `(x0, x1, y0, y1)`.
fn pixel_bounds(r: Region, w: usize, h: usize) -> (usize, usize, usize, usize) {
    let px = |v: f64, n: usize| if v.is_finite() { libm::round(v.clamp(0.0, 1.0) * n as f64) as usize } else { 0 };
    (px(r.x0, w), px(r.x1, w), px(r.y0, h), px(r.y1, h))
}

/// The pixels of `bounds` less `border` of each side.
fn inset_bounds((x0, x1, y0, y1): (usize, usize, usize, usize), border: f32) -> (usize, usize, usize, usize) {
    let (bx, by) = (((x1.saturating_sub(x0)) as f32 * border) as usize, ((y1.saturating_sub(y0)) as f32 * border) as usize);
    (x0.saturating_add(bx), x1.saturating_sub(bx), y0.saturating_add(by), y1.saturating_sub(by))
}

/// The sRGB-encoded histogram of the pixels of `bounds`, on a grid of at most about `max_samples`.
/// The dense end (the highlights, near 0 in linear light) then spreads over many more bins than a
/// linear scale would give it.
fn histogram(pixels: &[[f32; 3]], w: usize, (x0, x1, y0, y1): (usize, usize, usize, usize), max_samples: usize) -> ValueHistogram {
    let mut hist = ValueHistogram::new();
    let area = x1.saturating_sub(x0).saturating_mul(y1.saturating_sub(y0));
    let step = (libm::ceil(libm::sqrt(area as f64 / max_samples.max(1) as f64)) as usize).max(1);
    for y in (y0..y1).step_by(step) {
        for x in (x0..x1).step_by(step) {
            if let Some(p) = pixels.get(y.saturating_mul(w).saturating_add(x)) {
                hist.push(Encoding::Srgb.encode3(*p));
            }
        }
    }
    hist
}

/// The film edge of `scan`, searched for first outside `interior` (the picture less its border),
/// then over the whole scan against a bright reference the edge outshines (an uncropped camera
/// scan, whose film edge sits inside the area measured, beside the holder).
fn find_edge(scan: Scan<'_>, interior: Region) -> Option<FilmEdge> {
    let px = edge::samples(scan, interior, CLEAR_EDGE);
    if px.len() < MIN_CLEAR_SAMPLES {
        return None;
    }
    edge::find_base(scan, edge::clearest(&px), interior, true).or_else(|| edge::find_base(scan, edge::bright_band(&px), Region::EMPTY, true))
}

/// [`measure`], also saying where the film base came from and what was measured.
pub fn measure_scan(pixels: &[[f32; 3]], w: usize, h: usize, o: &MeasureOptions) -> Result<Measured, String> {
    if pixels.len() < w.saturating_mul(h) {
        return Err("the image is smaller than its size says".into());
    }
    let border = if o.border.is_finite() { o.border.clamp(0.0, 0.45) } else { 0.0 };
    let picture = o.picture.intersect(&Region::UNIT);
    let whole = !picture.is_finite() || picture.is_empty() || picture == Region::UNIT;
    let picture = if whole { Region::UNIT } else { picture };
    let interior = inset_bounds(pixel_bounds(picture, w, h), border);
    let (x0, x1, y0, y1) = interior;
    if x1 <= x0 || y1 <= y0 {
        return Err("the border leaves no pixels to measure".into());
    }
    let norm = |(x0, x1, y0, y1): (usize, usize, usize, usize)| {
        Region::new(x0 as f64 / w as f64, y0 as f64 / h as f64, x1 as f64 / w as f64, y1 as f64 / h as f64)
    };
    let scan = Scan { pixels, w, h };
    let found = if o.find_edge { find_edge(scan, norm(interior)) } else { None };
    // a whole scan whose film edge outlines the frame is measured inside the frame, without the holder
    let mut bounds = interior;
    let mut hist = histogram(pixels, w, interior, o.max_samples);
    if let Some(e) = found {
        let frame = e.region.intersect(&Region::UNIT);
        if whole && frame.area() >= MIN_FRAME_AREA && frame != Region::UNIT {
            let inner = inset_bounds(pixel_bounds(frame, w, h), border);
            let inside = histogram(pixels, w, inner, o.max_samples);
            if inside.count() as usize >= MIN_CLEAR_SAMPLES {
                (bounds, hist) = (inner, inside);
            }
        }
    }
    if hist.count() == 0 {
        return Err("no pixels to measure".into());
    }
    let q = |ch: usize, frac: f32| hist.quantile(ch, frac).map(color::srgb_decode).ok_or_else(|| "empty histogram".to_string());
    let mut m = Measurement { base: [0.0; 3], black: [0.0; 3], white: [0.0; 3], balance: [1.0; 3] };
    let mut median = [0.0; 3];
    for (ch, med) in median.iter_mut().enumerate() {
        m.base[ch] = q(ch, 1.0 - o.base_clip.clamp(0.0, 0.5))?;
        m.black[ch] = q(ch, 1.0 - o.black_clip.clamp(0.0, 0.5))?;
        m.white[ch] = q(ch, o.white_clip.clamp(0.0, 0.5))?;
        *med = q(ch, 0.5)?;
        if let Some(e) = found {
            // the film edge is the base itself; nothing in the picture counts as clearer than it
            m.base[ch] = e.base[ch];
            m.black[ch] = m.black[ch].min(e.base[ch]);
        }
        if m.white[ch] >= m.black[ch] {
            return Err("the scan has no tonal range between black and white (a flat image, or the border leaves too little)".into());
        }
    }
    if o.neutral {
        m.balance = neutral_balance(&m, median);
    }
    Ok(Measured { measurement: m, edge: found, area: norm(bounds) })
}

/// Per-channel gammas that bring each channel's median positive to the geometric mean of the
/// three: the scene averages grey, black and white stay put.
fn neutral_balance(m: &Measurement, median: [f32; 3]) -> [f32; 3] {
    let Some(a) = m.analysis(None) else { return [1.0; 3] };
    let c = Converter::new(&a, &Params { tone: Tone::Linear, ..Params::default() }, Encoding::Linear, None);
    let out = c.convert(median).map(|v| v.clamp(1e-3, 0.999));
    let target = (libm::logf(out[0]) + libm::logf(out[1]) + libm::logf(out[2])) / 3.0;
    out.map(|v| {
        let b = target / libm::logf(v);
        if b.is_finite() { b.clamp(0.4, 2.5) } else { 1.0 }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{RANGE_STOPS, film};

    const BASE: [f32; 3] = [0.6, 0.35, 0.15];

    /// A synthetic negative: a log ramp of scene exposures across the width, with a cast in the
    /// blue mid-tones the neutral balance should take out, framed by a border of film base.
    fn scan(w: usize, h: usize) -> Vec<[f32; 3]> {
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let inside = x >= w / 10 && x < w - w / 10 && y >= h / 10 && y < h - h / 10;
                let s = x as f32 / (w - 1) as f32;
                let e = libm::exp2f(s * RANGE_STOPS);
                px.push(if inside {
                    [film::transmittance(e, BASE[0]), film::transmittance(e, BASE[1]), film::transmittance(e, BASE[2]) * 0.8]
                } else {
                    BASE
                });
            }
        }
        px
    }

    #[test]
    fn measures_base_levels_and_balance_of_a_synthetic_negative() {
        let (w, h) = (300, 200);
        let px = scan(w, h);
        let m = measure(&px, w, h, &MeasureOptions { border: 0.12, ..MeasureOptions::default() }).unwrap();
        for ch in 0..3 {
            assert!(m.white[ch] < m.black[ch] && m.black[ch] <= m.base[ch] * 1.01, "{m:?}");
        }
        assert!(m.balance[2] != 1.0, "the blue cast gets a balance: {m:?}");
        // With the border in the measured area, the base is the border.
        let framed = measure(&px, w, h, &MeasureOptions { border: 0.0, ..MeasureOptions::default() }).unwrap();
        for ch in 0..3 {
            assert!((framed.base[ch] - BASE[ch]).abs() < 0.01, "{framed:?}");
        }
        let a = m.analysis(None).unwrap();
        assert!(a.white.iter().zip(a.black).all(|(w, b)| *w > b));
        // A picked base is black; the measured white point stays.
        let picked = m.analysis(Some(BASE)).unwrap();
        assert_eq!(picked.base, BASE);
        assert_eq!(picked.black, [1.0; 3]);
    }

    use crate::edge::tests::{BASE as FILM_BASE, close, holder_scan, negative};

    fn edge_of(px: &[[f32; 3]], w: usize, h: usize, o: &MeasureOptions) -> Measured {
        measure_scan(px, w, h, o).unwrap()
    }

    #[test]
    fn the_base_is_read_from_the_rebate() {
        let (w, h) = (400, 300);
        let px = negative(w, h, 0.015);
        let m = edge_of(&px, w, h, &MeasureOptions::default());
        let e = m.edge.expect("the rebate is found");
        assert!(close(e.base, FILM_BASE, 1e-3), "{e:?}");
        assert!(e.region.y0 < 0.03 || e.region.y1 > 0.97, "{e:?}");
        assert_eq!(m.measurement.base, e.base);
        // the estimate alone reads the picture's clearest film, denser than the base
        let est = edge_of(&px, w, h, &MeasureOptions { find_edge: false, ..MeasureOptions::default() });
        assert_eq!(est.edge, None);
        assert!(!close(est.measurement.base, FILM_BASE, 0.02), "{est:?}");
    }

    #[test]
    fn without_a_rebate_the_base_is_estimated_as_before() {
        let (w, h) = (400, 300);
        let px = negative(w, h, 0.0);
        let m = edge_of(&px, w, h, &MeasureOptions::default());
        assert_eq!(m.edge, None, "{m:?}");
        let off = edge_of(&px, w, h, &MeasureOptions { find_edge: false, ..MeasureOptions::default() });
        assert_eq!(m, off);
    }

    /// A holder gap (light through no film, clipped in a scan exposed for the film) at the top, the
    /// rebate at the bottom: the gap is not the base.
    #[test]
    fn clipped_bare_light_is_not_the_base() {
        let (w, h) = (400, 300);
        let mut px = negative(w, h, 0.015);
        for p in px.iter_mut().take(4 * w) {
            *p = [1.0, 0.995, 0.99];
        }
        let e = edge_of(&px, w, h, &MeasureOptions::default()).edge.expect("the rebate is found");
        assert!(close(e.base, FILM_BASE, 1e-3), "{e:?}");
    }

    /// A raw's white-balance gains lift the rebate above 1. It is film; a holder gap at every
    /// channel's white level is not.
    #[test]
    fn a_raw_rebate_above_one_is_film_and_clipped_light_is_not() {
        let (w, h) = (240, 180);
        let gain = [2.0f32, 1.0, 1.6];
        let mut px: Vec<[f32; 3]> = negative(w, h, 0.02).iter().map(|p| [0, 1, 2].map(|i| p[i] * gain[i])).collect();
        for y in 0..h {
            for x in 0..4 {
                px[y * w + x] = gain;
            }
        }
        let e = edge_of(&px, w, h, &MeasureOptions::default()).edge.expect("the rebate is found");
        assert!(close(e.base, [0, 1, 2].map(|i| FILM_BASE[i] * gain[i]), 1e-3), "{e:?}");
    }

    /// Film has grain, clipped light is flat: a raw rebate that is itself the brightest thing in the
    /// scan (lifted above 1, no holder gap) is film, not clipping.
    #[test]
    fn an_unclipped_raw_rebate_that_is_the_brightest_thing_is_still_film() {
        let (w, h) = (240, 180);
        let gain = [2.0f32, 1.0, 1.6];
        let px: Vec<[f32; 3]> = negative(w, h, 0.02)
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let g = 1.0 + 0.01 * ((i.wrapping_mul(2_654_435_761) % 1000) as f32 / 1000.0 - 0.5);
                [0, 1, 2].map(|k| p[k] * gain[k] * g)
            })
            .collect();
        let e = edge_of(&px, w, h, &MeasureOptions::default()).edge.expect("the rebate is found");
        assert!(close(e.base, [0, 1, 2].map(|i| FILM_BASE[i] * gain[i]), 0.02), "{e:?}");
    }

    /// An uncropped camera scan in a holder: the rebate is found and outlines the frame, and the levels
    /// are measured inside the frame, not over the holder.
    #[test]
    fn a_camera_scan_in_a_holder_is_measured_inside_the_frame() {
        let (px, w, h, frame) = holder_scan();
        let m = edge_of(&px, w, h, &MeasureOptions::default());
        let e = m.edge.expect("the rebate is found");
        assert!(close(e.base, FILM_BASE, 1e-3), "{e:?}");
        let (f0, f1) = (frame.0 as f64 / w as f64, frame.1 as f64 / w as f64);
        assert!(m.area.x0 > f0 && m.area.x1 < f1, "measured {:?}, frame {f0}..{f1}", m.area);
        // the estimate alone measures over the holder
        let est = edge_of(&px, w, h, &MeasureOptions { find_edge: false, ..MeasureOptions::default() });
        assert!(est.area.x0 < f0, "{:?}", est.area);
    }

    /// A crop well inside the frame holds no film edge: the search still finds it in the rest of the
    /// scan, and the levels stay the crop's.
    #[test]
    fn a_crop_well_inside_the_frame_still_finds_the_rebate() {
        let (px, w, h, _) = holder_scan();
        let picture = Region::new(0.35, 0.3, 0.65, 0.7);
        let m = edge_of(&px, w, h, &MeasureOptions { picture, ..MeasureOptions::default() });
        let e = m.edge.expect("the rebate is found");
        assert!(close(e.base, FILM_BASE, 1e-3), "{e:?}");
        assert!(m.area.x0 >= picture.x0 && m.area.x1 <= picture.x1 && m.area.y0 >= picture.y0 && m.area.y1 <= picture.y1, "{:?}", m.area);
    }

    #[test]
    fn a_bad_picture_region_measures_the_whole_scan() {
        let (w, h) = (400, 300);
        let px = negative(w, h, 0.0);
        let whole = edge_of(&px, w, h, &MeasureOptions::default());
        for picture in [
            Region::new(f64::NAN, 0.0, 1.0, 1.0),
            Region::new(0.6, 0.6, 0.4, 0.4),
            Region::new(2.0, 2.0, 3.0, 3.0),
            Region::new(-1.0, -1.0, 2.0, 2.0),
        ] {
            assert_eq!(edge_of(&px, w, h, &MeasureOptions { picture, ..MeasureOptions::default() }), whole, "{picture:?}");
        }
    }

    #[test]
    fn bad_input_is_an_error_not_a_panic() {
        assert!(measure(&[], 0, 0, &MeasureOptions::default()).is_err());
        assert!(measure(&[[0.5; 3]; 4], 10, 10, &MeasureOptions::default()).is_err(), "short buffer");
        assert!(measure(&[[0.5; 3]; 100], 10, 10, &MeasureOptions::default()).is_err(), "flat image");
        let px = scan(40, 30);
        assert!(measure(&px, 40, 30, &MeasureOptions { border: f32::NAN, ..MeasureOptions::default() }).is_ok());
        // One sample has no range: an error too.
        assert!(measure(&px, 40, 30, &MeasureOptions { max_samples: 0, ..MeasureOptions::default() }).is_err());
        let nan = vec![[f32::NAN, f32::INFINITY, -1.0]; 100];
        assert!(measure(&nan, 10, 10, &MeasureOptions::default()).is_err());
    }
}
