//! Minimal pure-Rust PE/COFF resource extractor.
//!
//! Replaces pe-parse for the single use case in lsfg-shader: reading the
//! RT_RCDATA (type 10) resources from a PE32/PE32+ image into a map keyed by
//! numeric resource ID. Matches the old on_resource() callback semantics:
//! only type == RT_RCDATA with non-empty data is kept, and the key is the raw
//! second-level directory ID.

use std::collections::HashMap;

const RT_RCDATA: u32 = 10;
const IMAGE_DIRECTORY_ENTRY_RESOURCE: usize = 2;
const IMAGE_RESOURCE_DATA_IS_DIRECTORY: u32 = 0x8000_0000;

fn read_u16(data: &[u8], off: usize) -> Result<u16, String> {
    let end = off.checked_add(2).ok_or_else(|| "offset overflow".to_string())?;
    let bytes = data
        .get(off..end)
        .ok_or_else(|| format!("truncated u16 at 0x{off:x}"))?;
    Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn read_u32(data: &[u8], off: usize) -> Result<u32, String> {
    let end = off.checked_add(4).ok_or_else(|| "offset overflow".to_string())?;
    let bytes = data
        .get(off..end)
        .ok_or_else(|| format!("truncated u32 at 0x{off:x}"))?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

struct Section {
    virtual_address: u32,
    virtual_size: u32,
    raw_size: u32,
    raw_pointer: u32,
}

fn rva_to_file_offset(sections: &[Section], rva: u32, size: u32) -> Option<usize> {
    for s in sections {
        let span = s.virtual_size.max(s.raw_size);
        let start = s.virtual_address;
        let end = start.checked_add(span)?;
        if rva >= start && rva < end {
            let delta = rva.checked_sub(start)?;
            let max_delta = s.raw_size.checked_sub(delta)?;
            if size > max_delta {
                return None;
            }
            return Some(s.raw_pointer.checked_add(delta)? as usize);
        }
    }
    None
}

fn parse_resource_dir(
    data: &[u8],
    res_base: usize,
    rel_offset: usize,
    depth: u32,
    type_id: u32,
    name_id: u32,
    sections: &[Section],
    out: &mut HashMap<u32, Vec<u8>>,
) -> Result<(), String> {
    let dir_off = res_base
        .checked_add(rel_offset)
        .ok_or_else(|| "resource directory offset overflow".to_string())?;
    if dir_off + 16 > data.len() {
        return Err(format!("resource directory out of bounds at 0x{dir_off:x}"));
    }
    let name_entries = read_u16(data, dir_off + 12)? as usize;
    let id_entries = read_u16(data, dir_off + 14)? as usize;
    let total = name_entries
        .checked_add(id_entries)
        .ok_or_else(|| "resource entry count overflow".to_string())?;

    for i in 0..total {
        let entry_off = dir_off
            .checked_add(16)
            .and_then(|v| v.checked_add(i * 8))
            .ok_or_else(|| "resource entry offset overflow".to_string())?;
        let id = read_u32(data, entry_off)?;
        let offset_field = read_u32(data, entry_off + 4)?;

        let (cur_type, cur_name) = match depth {
            0 => (id, 0),
            1 => (type_id, id),
            _ => (type_id, name_id),
        };

        if offset_field & IMAGE_RESOURCE_DATA_IS_DIRECTORY != 0 {
            if depth >= 2 {
                return Err(format!("resource tree too deep at depth {depth}"));
            }
            let sub_rel = (offset_field & !IMAGE_RESOURCE_DATA_IS_DIRECTORY) as usize;
            parse_resource_dir(
                data,
                res_base,
                sub_rel,
                depth + 1,
                cur_type,
                cur_name,
                sections,
                out,
            )?;
        } else {
            let data_entry_off = res_base
                .checked_add(offset_field as usize)
                .ok_or_else(|| "resource data entry offset overflow".to_string())?;
            let data_rva = read_u32(data, data_entry_off)?;
            let data_size = read_u32(data, data_entry_off + 4)?;
            // pe-parse reads codepage/reserved too; bounds-check the whole entry.
            let _codepage = read_u32(data, data_entry_off + 8)?;
            let _reserved = read_u32(data, data_entry_off + 12)?;
            if cur_type == RT_RCDATA && data_size > 0 {
                if let Some(file_off) = rva_to_file_offset(sections, data_rva, data_size) {
                    let end = file_off
                        .checked_add(data_size as usize)
                        .ok_or_else(|| "resource data offset overflow".to_string())?;
                    let blob = data
                        .get(file_off..end)
                        .ok_or_else(|| "resource data out of bounds".to_string())?;
                    out.insert(cur_name, blob.to_vec());
                }
                // Invalid RVA/size: pe-parse yields an empty buffer, which
                // on_resource skips, so leave the resource out silently.
            }
        }
    }
    Ok(())
}

/// Parse a PE image and return all RT_RCDATA resources keyed by numeric ID.
pub fn parse_pe_resources(data: &[u8]) -> Result<HashMap<u32, Vec<u8>>, String> {
    if data.len() < 0x40 {
        return Err("file too small for DOS header".to_string());
    }
    if read_u16(data, 0)? != 0x5A4D {
        return Err("missing MZ signature".to_string());
    }
    let e_lfanew = read_u32(data, 0x3C)? as usize;
    let pe_sig = read_u32(data, e_lfanew)?;
    if pe_sig != 0x0000_4550 {
        return Err("missing PE signature".to_string());
    }
    let coff = e_lfanew
        .checked_add(4)
        .ok_or_else(|| "PE header offset overflow".to_string())?;
    let num_sections = read_u16(data, coff + 2)? as usize;
    let size_of_optional = read_u16(data, coff + 16)? as usize;
    let opt = coff
        .checked_add(20)
        .ok_or_else(|| "optional header offset overflow".to_string())?;
    if opt.checked_add(size_of_optional).map_or(true, |end| end > data.len()) {
        return Err("optional header out of bounds".to_string());
    }
    let magic = read_u16(data, opt)?;
    let (data_dir_base, num_rva_off) = match magic {
        0x010B => (opt + 96, opt + 92), // PE32
        0x020B => (opt + 112, opt + 108), // PE32+
        other => return Err(format!("unsupported optional header magic 0x{other:x}")),
    };
    let num_rva = read_u32(data, num_rva_off)? as usize;
    if num_rva <= IMAGE_DIRECTORY_ENTRY_RESOURCE {
        return Ok(HashMap::new());
    }
    let res_dir_off = data_dir_base + IMAGE_DIRECTORY_ENTRY_RESOURCE * 8;
    let res_rva = read_u32(data, res_dir_off)?;
    let _res_size = read_u32(data, res_dir_off + 4)?;
    if res_rva == 0 {
        return Ok(HashMap::new());
    }

    let sec_table = opt + size_of_optional;
    let mut sections = Vec::with_capacity(num_sections);
    for i in 0..num_sections {
        let off = sec_table + i * 40;
        if off + 40 > data.len() {
            return Err("section table out of bounds".to_string());
        }
        sections.push(Section {
            virtual_size: read_u32(data, off + 8)?,
            virtual_address: read_u32(data, off + 12)?,
            raw_size: read_u32(data, off + 16)?,
            raw_pointer: read_u32(data, off + 20)?,
        });
    }

    let res_base = rva_to_file_offset(&sections, res_rva, 16)
        .ok_or_else(|| "resource directory RVA not mapped".to_string())?;
    let mut out = HashMap::new();
    parse_resource_dir(data, res_base, 0, 0, 0, 0, &sections, &mut out)?;
    Ok(out)
}
