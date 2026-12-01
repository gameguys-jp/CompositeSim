//! オフライン (Python) が書き出した「バンドル」(配列とスカラ) を読む。
//!
//! 形式: `manifest.json` = {"format": 版, "arrays": {名前: {"dtype": "f32"|"f64"|"i32"|"u32", "shape": [...], "offset": バイト}},
//! "scalars": {名前: 数値}} と、配列を並べた `data.bin` (リトルエンディアン、C の順)。
//!
//! 版 (`FORMAT`、Python の `export.BUNDLE_FORMAT` と同じ値) は、書き出しかランタイムを変えて、前の版のランタイムとバンドルの
//! 組が読めなくなる (読み違える) ときに上げる。ランタイムは同じ版のバンドルだけを読む。版のないバンドル (2026-12-01 より前に
//! 書いたもの) は 1 として読む (それより古いものは、中の項目の検査で止まることがある)。

use std::path::Path;

use serde_json::Value;

use crate::gpu::Res;

/// このランタイムが読むバンドルの版
pub const FORMAT: u32 = 1;

pub struct Bundle {
    meta: Value,
    data: Vec<u8>,
}

impl Bundle {
    pub fn load(dir: &Path) -> Res<Bundle> {
        let m = std::fs::read_to_string(dir.join("manifest.json")).map_err(|e| format!("{}: {e}", dir.display()))?;
        let meta: Value = serde_json::from_str(&m).map_err(|e| format!("manifest.json: {e}"))?;
        let f = match meta.get("format") {
            None => 1,
            Some(v) => v.as_u64().ok_or("manifest.json: format が整数ではありません")?,
        };
        if f != FORMAT as u64 {
            return Err(format!(
                "{}: バンドルの版 {f} はこのランタイムの版 {FORMAT} と違います (同じ版のランタイムを使うか、バンドルを書き出し直してください)",
                dir.display()
            ));
        }
        let data = std::fs::read(dir.join("data.bin")).map_err(|e| format!("data.bin: {e}"))?;
        Ok(Bundle { meta, data })
    }

    fn entry(&self, name: &str) -> Res<&Value> {
        self.meta["arrays"].get(name).ok_or_else(|| format!("バンドルに配列 {name} がありません"))
    }

    pub fn has(&self, name: &str) -> bool {
        self.meta["arrays"].get(name).is_some()
    }

    pub fn has_scalar(&self, name: &str) -> bool {
        self.meta["scalars"].get(name).is_some()
    }

    pub fn shape(&self, name: &str) -> Res<Vec<usize>> {
        Ok(self.entry(name)?["shape"].as_array().ok_or("shape")?.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect())
    }

    fn raw(&self, name: &str, dtype: &str, size: usize) -> Res<&[u8]> {
        let e = self.entry(name)?;
        let dt = e["dtype"].as_str().unwrap_or("");
        if dt != dtype {
            return Err(format!("{name}: dtype {dt} (期待 {dtype})"));
        }
        let n: usize = self.shape(name)?.iter().product();
        let off = e["offset"].as_u64().ok_or("offset")? as usize;
        self.data.get(off..off + n * size).ok_or_else(|| format!("{name}: data.bin が短い"))
    }

    pub fn f32(&self, name: &str) -> Res<Vec<f32>> {
        Ok(self.raw(name, "f32", 4)?.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    pub fn f64(&self, name: &str) -> Res<Vec<f64>> {
        Ok(self.raw(name, "f64", 8)?.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect())
    }

    pub fn i32(&self, name: &str) -> Res<Vec<i32>> {
        Ok(self.raw(name, "i32", 4)?.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    pub fn u32(&self, name: &str) -> Res<Vec<u32>> {
        Ok(self.raw(name, "u32", 4)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    pub fn scalar(&self, name: &str) -> Res<f64> {
        self.meta["scalars"].get(name).and_then(|v| v.as_f64()).ok_or_else(|| format!("バンドルにスカラ {name} がありません"))
    }

    pub fn int(&self, name: &str) -> Res<i64> {
        let v = self.scalar(name)?;
        if v.fract() != 0.0 {
            return Err(format!("{name} = {v} は整数ではありません"));
        }
        Ok(v as i64)
    }

    pub fn uint(&self, name: &str) -> Res<u32> {
        let v = self.int(name)?;
        u32::try_from(v).map_err(|_| format!("{name} = {v} は範囲外"))
    }
}
