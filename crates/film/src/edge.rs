//! The film base found on the film's unexposed edge: the rebate between frames, or the clear
//! margin a holder leaves around the picture. That edge is the film base itself, so a base found
//! there is exact, where the brightest part of the picture ([`crate::measure`]'s fallback) is only
//! the clearest film the scene happened to leave.
//!
//! On a camera scan the film sits inside a holder, so the edge can be far from the scan's own
//! edges, and a holder gap or a light leak can be brighter than the film. The search looks at small
//! tiles outside the picture. A tile qualifies when it is uniform, clearer than the clearest part of
//! the picture in every channel, not clipped, and not far brighter than film can be. Among the
//! tiles that qualify, the brightest group of one colour wins if it is shaped like a film edge:
//! lines across the scan, not a solid patch.

use crate::color::luminance;

/// A rectangle in normalised image coordinates (0..1 of the width and height, `x0 < x1`,
/// `y0 < y1` when not empty).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Region {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl Region {
    /// The whole image.
    pub const UNIT: Self = Self { x0: 0.0, y0: 0.0, x1: 1.0, y1: 1.0 };
    /// No area: a search outside it covers the whole image.
    pub const EMPTY: Self = Self { x0: 0.0, y0: 0.0, x1: 0.0, y1: 0.0 };

    pub const fn new(x0: f64, y0: f64, x1: f64, y1: f64) -> Self {
        Self { x0, y0, x1, y1 }
    }

    pub fn is_empty(&self) -> bool {
        !(self.x1 > self.x0 && self.y1 > self.y0)
    }

    pub fn width(&self) -> f64 {
        self.x1 - self.x0
    }

    pub fn height(&self) -> f64 {
        self.y1 - self.y0
    }

    pub fn area(&self) -> f64 {
        if self.is_empty() { 0.0 } else { self.width() * self.height() }
    }

    pub fn intersect(&self, o: &Self) -> Self {
        Self::new(self.x0.max(o.x0), self.y0.max(o.y0), self.x1.min(o.x1), self.y1.min(o.y1))
    }

    pub fn union(&self, o: &Self) -> Self {
        Self::new(self.x0.min(o.x0), self.y0.min(o.y0), self.x1.max(o.x1), self.y1.max(o.y1))
    }

    /// This region less `fraction` of its width and height on each side.
    pub fn inset(&self, fraction: f64) -> Self {
        let (dx, dy) = (self.width() * fraction, self.height() * fraction);
        Self::new(self.x0 + dx, self.y0 + dy, self.x1 - dx, self.y1 - dy)
    }

    /// Whether every coordinate is a finite number.
    pub fn is_finite(&self) -> bool {
        [self.x0, self.y0, self.x1, self.y1].iter().all(|v| v.is_finite())
    }
}

/// A film base found on the film's edge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FilmEdge {
    /// The film base, in the scan's values (linear light, per channel).
    pub base: [f32; 3],
    /// Where it was found: the bounding box of the tiles that agreed, normalised. Around a frame,
    /// this outlines the frame.
    pub region: Region,
}

/// A scan the search reads: `w × h` linear samples, row-major. Values may exceed 1, as a raw's
/// white-balance gains can lift an unclipped film edge above 1.
#[derive(Clone, Copy, Debug)]
pub struct Scan<'a> {
    pub pixels: &'a [[f32; 3]],
    pub w: usize,
    pub h: usize,
}

/// Side of the tiles searched, as a fraction of the scan's long edge: smaller than the thinnest
/// rebate or holder margin worth finding (about 1 % of a scan).
const TILE: f64 = 0.005;
/// Most tiles searched along one axis. This caps the search's cost, whatever the scan's size.
const TILE_GRID: usize = 240;
/// Fewest tiles that must agree before a film edge counts as found. One odd tile is noise or a
/// speck.
const MIN_TILES: usize = 6;
/// Tiles within this fraction of each other in every channel are the same film edge. Unexposed
/// film is one colour along its whole length. A clear area of the picture that happens to run
/// along the frame changes colour.
const SAME_EDGE: f32 = 0.05;
/// A film edge reaches across at least this much of the scan…
const EDGE_SPAN: f64 = 0.5;
/// …and is one strip at most this thick…
const EDGE_THIN: f64 = 0.04;
/// …or its tiles cover at most this much of their bounding box (strips around a frame, not a
/// solid patch).
const EDGE_FILL: f64 = 0.35;
/// A tile is uniform when the interquartile range of its luminance is below this fraction of its
/// median.
const UNIFORM: f32 = 0.08;
/// Unexposed film is the clearest film there is. In every channel it is at least this fraction of
/// the clearest part of the picture (a little under 1, for noise and falloff), and it is clearer
/// overall by [`EDGE_CLEARER`]…
const EDGE_MIN: f32 = 0.97;
const EDGE_CLEARER: f32 = 1.08;
/// …and at most this many times as bright: a sanity bound only. A crop of a high-key frame can
/// hold nothing near the base, so the film edge may be several times brighter than the picture's
/// clearest part. Bare light through a holder gap or a leak is told apart by clipping
/// ([`CLIPPED`]) in a scan exposed for the film.
const EDGE_MAX: f32 = 8.0;
/// Clipped light is a plateau. A tile is clipped when at least [`PLATEAU`] of its pixels sit within
/// this fraction of a channel's largest value in the scan. Film never does that, because it has
/// grain, even when it is the brightest thing in the scan (an unclipped rebate lifted above 1 by a
/// raw's white-balance gains). Light at the sensor's white level, or a rendered file's, does
/// plateau, whatever that level is per channel.
const CLIPPED: f32 = 0.9995;
/// The share of a tile's pixels at the plateau that makes it clipped.
const PLATEAU: f32 = 0.5;
/// Smallest channel maximum that can be a white level. Below it nothing in the scan clipped, and
/// the clipping test is skipped. A scan whose bare light (a holder gap) stays under it in every
/// channel was not exposed hard enough to clip it, and such a gap can then pass the other tests as
/// film; a base picked from the scan is for that case.
const WHITE: f32 = 0.98;
/// Long edge, in samples, of the grid the scan's per-channel peak is read on.
const PEAK_EDGE: usize = 512;

/// The `p`-quantile (0..1) of `v`, which is reordered in place; 0 when `v` is empty.
pub(crate) fn quantile(v: &mut [f32], p: f64) -> f32 {
    let Some(last) = v.len().checked_sub(1) else { return 0.0 };
    let k = libm::round((last as f64) * p.clamp(0.0, 1.0)) as usize;
    let (_, x, _) = v.select_nth_unstable_by(k.min(last), f32::total_cmp);
    *x
}

/// Per-channel median of `px` (0 when empty).
pub(crate) fn median(px: &[[f32; 3]]) -> [f32; 3] {
    let mut ch: Vec<f32> = Vec::with_capacity(px.len());
    [0, 1, 2].map(|i| {
        ch.clear();
        ch.extend(px.iter().map(|p| p[i]));
        quantile(&mut ch, 0.5)
    })
}

/// Whether a sample can be read: finite and above zero in every channel.
pub(crate) fn usable(p: &[f32; 3]) -> bool {
    p.iter().all(|c| c.is_finite() && *c > 0.0)
}

/// Usable samples of `scan` inside `r`, on a grid of at most about `edge`² points over `r`.
pub(crate) fn samples(scan: Scan<'_>, r: Region, edge: usize) -> Vec<[f32; 3]> {
    let (w, h) = (scan.w, scan.h);
    let r = r.intersect(&Region::UNIT);
    if w == 0 || h == 0 || !r.is_finite() || r.is_empty() {
        return Vec::new();
    }
    let x0 = ((r.x0 * w as f64) as usize).min(w - 1);
    let y0 = ((r.y0 * h as f64) as usize).min(h - 1);
    let x1 = (libm::ceil(r.x1 * w as f64) as usize).clamp(x0 + 1, w);
    let y1 = (libm::ceil(r.y1 * h as f64) as usize).clamp(y0 + 1, h);
    let step = (x1 - x0).max(y1 - y0).div_ceil(edge.max(1)).max(1);
    let mut out = Vec::with_capacity((x1 - x0).div_ceil(step).saturating_mul((y1 - y0).div_ceil(step)));
    for y in (y0..y1).step_by(step) {
        for x in (x0..x1).step_by(step) {
            if let Some(p) = scan.pixels.get(y.saturating_mul(w).saturating_add(x))
                && usable(p)
            {
                out.push(*p);
            }
        }
    }
    out
}

/// The clearest part of the picture `px`: the per-channel median of its brightest percent.
pub fn clearest(px: &[[f32; 3]]) -> [f32; 3] {
    let mut ys: Vec<f32> = px.iter().map(|p| luminance(*p)).collect();
    let bright = quantile(&mut ys, 0.99);
    let top: Vec<[f32; 3]> = px.iter().copied().filter(|p| luminance(*p) >= bright).collect();
    median(&top)
}

/// Per-channel median of the samples of `px` between the 85th and 95th percentiles of luminance:
/// a bright reference that a film edge taking up a few percent of the scan doesn't reach into.
pub fn bright_band(px: &[[f32; 3]]) -> [f32; 3] {
    let mut ys: Vec<f32> = px.iter().map(|p| luminance(*p)).collect();
    let (a, b) = (quantile(&mut ys, 0.85), quantile(&mut ys, 0.95));
    let band: Vec<[f32; 3]> = px.iter().copied().filter(|p| (a..=b).contains(&luminance(*p))).collect();
    median(&band)
}

/// One tile that passed: its colour, where it is and its luminance.
type Tile = ([f32; 3], Region, f32);

/// Finds the film base on the unexposed edge of the film, anywhere in `scan` outside `interior`
/// (normalised; the picture less its border, or [`Region::EMPTY`] to search the whole scan).
/// `clear` is the clearest part of the picture ([`clearest`]), or a bright reference that the film
/// edge outshines ([`bright_band`]) when the edge may lie inside the picture's area. Hues aren't
/// compared: the picture's clearest shadows still hold some dye, so they are more orange than the
/// base. `one_strip` lets one thin strip count as an edge (the band around a picture, where a
/// gradient's clear line can't run); otherwise the edge must be strips around a frame. `None` when
/// fewer than [`MIN_TILES`] qualifying tiles agree.
pub fn find_base(scan: Scan<'_>, clear: [f32; 3], interior: Region, one_strip: bool) -> Option<FilmEdge> {
    let clear_y = luminance(clear);
    if !(clear_y.is_finite() && clear_y > 0.0) || !usable(&clear) || !interior.is_finite() {
        return None;
    }
    if scan.w == 0 || scan.h == 0 || scan.pixels.len() < scan.w.saturating_mul(scan.h) {
        return None;
    }
    let (w, h) = (scan.w as f64, scan.h as f64);
    let long = w.max(h);
    // tile side and step, in normalised units of each axis
    let (tw, th) = ((TILE * long / w).min(1.0), (TILE * long / h).min(1.0));
    let (sx, sy) = ((tw / 2.0).max(1.0 / TILE_GRID as f64), (th / 2.0).max(1.0 / TILE_GRID as f64));
    // each channel's white level, where the scan reaches one (see CLIPPED)
    let peak = samples(scan, Region::UNIT, PEAK_EDGE).iter().fold([0.0f32; 3], |m, p| [0, 1, 2].map(|i| m[i].max(p[i])));
    let clipped = |px: &[[f32; 3]]| {
        (0..3).any(|i| {
            let at = px.iter().filter(|p| p[i] >= CLIPPED * peak[i]).count();
            peak[i] >= WHITE && at as f32 >= PLATEAU * px.len() as f32
        })
    };
    let mut found: Vec<Tile> = Vec::new();
    let mut ys: Vec<f32> = Vec::with_capacity(64);
    let mut px: Vec<[f32; 3]> = Vec::with_capacity(64);
    let mut y0 = 0.0;
    while y0 + th <= 1.0 + 1e-9 {
        let mut x0 = 0.0;
        while x0 + tw <= 1.0 + 1e-9 {
            let r = Region::new(x0, y0, x0 + tw, y0 + th);
            x0 += sx;
            if !r.intersect(&interior).is_empty() {
                continue;
            }
            tile_samples(scan, r, &mut px);
            if px.len() < 9 {
                continue;
            }
            ys.clear();
            ys.extend(px.iter().map(|p| luminance(*p)));
            let (q1, q2, q3) = (quantile(&mut ys, 0.25), quantile(&mut ys, 0.5), quantile(&mut ys, 0.75));
            if !(q2 > 0.0 && (q3 - q1) / q2 < UNIFORM) {
                continue;
            }
            let m = median(&px);
            let y = luminance(m);
            if clipped(&px) || m.iter().zip(&clear).any(|(c, k)| *c < EDGE_MIN * k) || y < EDGE_CLEARER * clear_y || y > EDGE_MAX * clear_y {
                continue;
            }
            found.push((m, r, y));
        }
        y0 += sy;
    }
    brightest_edge(found, (sx, sy), one_strip)
}

/// The brightest group of `found` tiles that looks like a film edge. From the top, each tile starts
/// a group of the tiles of its colour (every channel within [`SAME_EDGE`]); the first with at least
/// [`MIN_TILES`] tiles that looks like a film edge wins. A few stray bright tiles can't form one; a
/// film edge always does. A rejected group's core (its tiles within a quarter of [`SAME_EDGE`] of
/// its median colour: the patch it is) is spent, neither an anchor again nor part of a later group.
/// So a large clear patch costs one rejection, not one per tile, and no fragment of it passes for an
/// edge later. Its other tiles stay free, so a rebate a few percent off a brighter patch is still
/// found.
fn brightest_edge(mut found: Vec<Tile>, step: (f64, f64), one_strip: bool) -> Option<FilmEdge> {
    if found.len() < MIN_TILES {
        return None;
    }
    found.sort_by(|a, b| b.2.total_cmp(&a.2));
    let same = |a: &[f32; 3], b: &[f32; 3], tol: f32| a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol * y);
    let mut spent = vec![false; found.len()];
    for i in 0..found.len() {
        if spent.get(i).copied().unwrap_or(true) {
            continue;
        }
        let Some(anchor) = found.get(i).map(|t| t.0) else { continue };
        let members: Vec<usize> = (i..found.len())
            .filter(|k| !spent.get(*k).copied().unwrap_or(true) && found.get(*k).is_some_and(|u| same(&u.0, &anchor, SAME_EDGE)))
            .collect();
        let group: Vec<&Tile> = members.iter().filter_map(|k| found.get(*k)).collect();
        if group.len() >= MIN_TILES && looks_like_edge(&group, step, one_strip) {
            let colours: Vec<[f32; 3]> = group.iter().map(|t| t.0).collect();
            let region = group.iter().map(|t| t.1).reduce(|a, b| a.union(&b))?;
            return Some(FilmEdge { base: median(&colours), region });
        }
        let core = median(&group.iter().map(|u| u.0).collect::<Vec<_>>());
        for k in members {
            if found.get(k).is_some_and(|u| same(&u.0, &core, 0.25 * SAME_EDGE))
                && let Some(s) = spent.get_mut(k)
            {
                *s = true;
            }
        }
    }
    None
}

/// Whether `tiles` (on a grid of `step`) lie along a film edge. In one direction they cover at
/// least [`EDGE_SPAN`] of the scan, counting their distinct positions along it, so a few patches
/// far apart don't count as a line. Their bounding box is either one thin strip (at most
/// [`EDGE_THIN`] across; only when `one_strip`) or strips around a frame (the tiles cover at most
/// [`EDGE_FILL`] of it), not a solid patch.
fn looks_like_edge(tiles: &[&Tile], step: (f64, f64), one_strip: bool) -> bool {
    let Some(b) = tiles.iter().map(|t| t.1).reduce(|a, b| a.union(&b)) else { return false };
    let (w, h) = (b.width(), b.height());
    let area = w * h;
    let covered = |pos: &dyn Fn(&Region) -> f64, s: f64| {
        let mut at: Vec<i64> = tiles.iter().map(|t| libm::round(pos(&t.1) / s) as i64).collect();
        at.sort_unstable();
        at.dedup();
        at.len() as f64 * s
    };
    let along = covered(&|r| r.x0, step.0).max(covered(&|r| r.y0, step.1));
    let fill = tiles.len() as f64 * step.0 * step.1 / area;
    area > 0.0 && along >= EDGE_SPAN && ((one_strip && w.min(h) <= EDGE_THIN) || fill <= EDGE_FILL)
}

/// Up to 8 × 8 usable samples of `scan` spread over `r` (normalised), into `out`.
fn tile_samples(scan: Scan<'_>, r: Region, out: &mut Vec<[f32; 3]>) {
    out.clear();
    let (w, h) = (scan.w, scan.h);
    if w == 0 || h == 0 {
        return;
    }
    for j in 0..8 {
        let y = ((r.y0 + r.height() * (j as f64 + 0.5) / 8.0) * h as f64) as usize;
        for i in 0..8 {
            let x = ((r.x0 + r.width() * (i as f64 + 0.5) / 8.0) * w as f64) as usize;
            if let Some(p) = scan.pixels.get(y.min(h - 1).saturating_mul(w).saturating_add(x.min(w - 1)))
                && usable(p)
            {
                out.push(*p);
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Orange-masked base of the synthetic film (linear transmittance per channel).
    pub(crate) const BASE: [f32; 3] = [0.70, 0.45, 0.25];
    /// Density per decade of scene luminance, per layer (unequal, as real film's are).
    const GAMMA: [f32; 3] = [0.55, 0.62, 0.70];

    /// A scene value (linear, 0.005..1.3 times a colour) photographed on the synthetic film and scanned.
    pub(crate) fn on_film(l: [f32; 3]) -> [f32; 3] {
        [0, 1, 2].map(|i| BASE[i] * libm::powf(10.0, -GAMMA[i] * libm::log10f(l[i].max(1e-4) / 0.005).max(0.0)))
    }

    /// A synthetic negative of a scene: a grey ramp, clearest in the middle and densest at the sides,
    /// over colour bands; with a rebate strip (bare base) `strip` deep at the top and bottom.
    pub(crate) fn negative(w: usize, h: usize, strip: f64) -> Vec<[f32; 3]> {
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let fy = y as f64 / h as f64;
                px.push(if fy < strip || fy >= 1.0 - strip {
                    BASE
                } else {
                    let l = 0.02 * libm::powf(65.0, (2.0 * x as f32 / w as f32 - 1.0).abs());
                    let tint = match (fy * 4.0) as usize {
                        1 => [1.0, 0.6, 0.4],
                        2 => [0.4, 0.8, 1.0],
                        _ => [1.0, 1.0, 1.0],
                    };
                    on_film([l * tint[0], l * tint[1], l * tint[2]])
                });
            }
        }
        px
    }

    /// A camera scan as from a copy stand: the film runs the full height in the middle of a 3:2 scan
    /// (x 90..510 of 600), the rest a dim holder, with thin rebate strips along the frame's edges
    /// (not the scan's).
    pub(crate) fn holder_scan() -> (Vec<[f32; 3]>, usize, usize, (usize, usize)) {
        let (w, h) = (600, 400);
        let frame = (90, 510);
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                px.push(if x < frame.0 || x >= frame.1 {
                    [0.04, 0.045, 0.05]
                } else if x < frame.0 + 8 || x >= frame.1 - 8 || y < 6 || y >= h - 6 {
                    BASE
                } else {
                    let l = 0.01 * libm::powf(130.0, (x - frame.0) as f32 / (frame.1 - frame.0) as f32);
                    on_film([l; 3])
                });
            }
        }
        (px, w, h, frame)
    }

    pub(crate) fn close(a: [f32; 3], b: [f32; 3], tol: f32) -> bool {
        a.iter().zip(&b).all(|(x, y)| (x - y).abs() <= tol * y.abs().max(1e-6))
    }

    /// A large clear patch a little brighter than the rebate, and close to it in colour, is rejected
    /// (with the rebate it makes a solid area, not an edge); the rebate, a strip along the top, is
    /// still tried on its own and found.
    #[test]
    fn a_rebate_close_in_colour_to_a_brighter_rejected_patch_is_found() {
        let (w, h) = (600, 400);
        let patch = BASE.map(|c| c * 1.02);
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                px.push(if y < 8 {
                    BASE
                } else if (30..570).contains(&x) && (60..390).contains(&y) {
                    patch
                } else {
                    BASE.map(|c| c * 0.3)
                });
            }
        }
        let clear = BASE.map(|c| c * 0.5);
        let e = find_base(Scan { pixels: &px, w, h }, clear, Region::EMPTY, true).expect("the rebate is found");
        assert!(close(e.base, BASE, 1e-4), "base {:?}, not the patch {patch:?}", e.base);
        assert!(e.region.y1 < 0.1, "the strip along the top: {:?}", e.region);
    }

    /// A solid clear patch is not an edge, nor is a lone line shorter than half the scan.
    #[test]
    fn a_patch_or_a_short_line_is_not_a_film_edge() {
        let (w, h) = (400, 300);
        let mut px = vec![[0.05f32; 3]; w * h];
        for y in 100..200 {
            for x in 100..300 {
                px[y * w + x] = BASE;
            }
        }
        for x in 0..120 {
            px[x] = BASE;
            px[w + x] = BASE;
        }
        assert_eq!(find_base(Scan { pixels: &px, w, h }, [0.05; 3], Region::EMPTY, true), None);
    }

    #[test]
    fn hostile_input_finds_nothing_and_does_not_panic() {
        let px = negative(40, 30, 0.1);
        let scan = Scan { pixels: &px, w: 40, h: 30 };
        for clear in [[0.0; 3], [f32::NAN; 3], [f32::INFINITY, 1.0, 1.0], [-1.0; 3]] {
            assert_eq!(find_base(scan, clear, Region::EMPTY, true), None, "{clear:?}");
        }
        assert_eq!(find_base(scan, [0.1; 3], Region::new(f64::NAN, 0.0, 1.0, 1.0), true), None);
        // a buffer shorter than its size, no pixels, one pixel, a line
        assert_eq!(find_base(Scan { pixels: &px, w: 400, h: 300 }, [0.1; 3], Region::EMPTY, true), None);
        assert_eq!(find_base(Scan { pixels: &[], w: 0, h: 0 }, [0.1; 3], Region::EMPTY, true), None);
        assert_eq!(find_base(Scan { pixels: &[BASE], w: 1, h: 1 }, [0.1; 3], Region::EMPTY, true), None);
        let line = vec![BASE; 5000];
        let _ = find_base(Scan { pixels: &line, w: 5000, h: 1 }, [0.1; 3], Region::EMPTY, true);
        let _ = find_base(Scan { pixels: &line, w: 1, h: 5000 }, [0.1; 3], Region::EMPTY, false);
        let nan = vec![[f32::NAN, f32::INFINITY, -1.0]; 100 * 100];
        assert_eq!(find_base(Scan { pixels: &nan, w: 100, h: 100 }, [0.1; 3], Region::EMPTY, true), None);
        assert_eq!(quantile(&mut [], 0.5), 0.0);
        assert_eq!(median(&[]), [0.0; 3]);
        assert!(samples(scan, Region::new(2.0, 2.0, 3.0, 3.0), 64).is_empty());
    }
}
