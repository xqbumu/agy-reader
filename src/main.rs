//! agy-reader: dump Antigravity CLI conversations (~/.gemini/antigravity-cli/conversations/<id>.db)
//! to HTML, with every shell command + output collected into a separate panel.
//!
//! Step payloads are protobuf without a published schema; field numbers below were
//! reverse-engineered with `protoc --decode_raw`.

use rusqlite::{Connection, OpenFlags};
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;

// ---------- minimal protobuf wire walker ----------

enum Val<'a> {
    Int(u64),
    Bytes(&'a [u8]),
}

fn varint(b: &[u8], i: &mut usize) -> Option<u64> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let c = *b.get(*i)?;
        *i += 1;
        v |= ((c & 0x7f) as u64) << shift;
        if c < 0x80 {
            return Some(v);
        }
    }
    None
}

/// Parse one message level. None if bytes are not a valid message.
fn fields(b: &[u8]) -> Option<Vec<(u64, Val<'_>)>> {
    let (mut i, mut out) = (0, Vec::new());
    while i < b.len() {
        let tag = varint(b, &mut i)?;
        let v = match tag & 7 {
            0 => Val::Int(varint(b, &mut i)?),
            1 => {
                i += 8;
                Val::Int(0)
            }
            5 => {
                i += 4;
                Val::Int(0)
            }
            2 => {
                let n = varint(b, &mut i)? as usize;
                let s = b.get(i..i.checked_add(n)?)?;
                i += n;
                Val::Bytes(s)
            }
            _ => return None,
        };
        if i > b.len() {
            return None;
        }
        out.push((tag >> 3, v));
    }
    Some(out)
}

fn all(b: &[u8], f: u64) -> Vec<&[u8]> {
    fields(b)
        .unwrap_or_default()
        .into_iter()
        .filter_map(|(n, v)| match v {
            Val::Bytes(s) if n == f => Some(s),
            _ => None,
        })
        .collect()
}

fn get<'a>(b: &'a [u8], path: &[u64]) -> Option<&'a [u8]> {
    path.iter()
        .try_fold(b, |cur, &f| all(cur, f).into_iter().next())
}

fn int(b: &[u8], path: &[u64]) -> Option<u64> {
    let (last, head) = path.split_last()?;
    fields(get(b, head)?)?
        .into_iter()
        .find_map(|(n, v)| match v {
            Val::Int(x) if n == *last => Some(x),
            _ => None,
        })
}

fn text(b: &[u8], path: &[u64]) -> String {
    get(b, path)
        .map(|s| String::from_utf8_lossy(s).replace('\r', ""))
        .unwrap_or_default()
}

// ---------- conversation model ----------

struct Cmd {
    line: String,
    cwd: String,
    exit: Option<i32>,
    status: String,
    output: String,
}

enum Item {
    User(String),
    System(String),
    Model {
        thinking: String,
        text: String,
    },
    Tool {
        name: String,
        summary: String,
        args: Vec<(String, String)>,
        output: String,
        cmd: Option<Cmd>,
    },
    Error(String),
    Other(i64),
}

struct Step {
    idx: i64,
    ts: Option<u64>,
    item: Item,
}

fn data_dir() -> PathBuf {
    std::env::var_os("AGY_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var_os("HOME")
                .or_else(|| std::env::var_os("USERPROFILE"))
                .unwrap_or_default();
            PathBuf::from(home).join(".gemini").join("antigravity-cli")
        })
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.chars().all(|c| c.is_ascii_hexdigit() || c == '-')
}

fn open(id: &str) -> Result<Connection, String> {
    if !valid_id(id) {
        return Err(format!("bad session id: {id}"));
    }
    let p = data_dir().join("conversations").join(format!("{id}.db"));
    Connection::open_with_flags(&p, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .map_err(|e| format!("{}: {e}", p.display()))
}

fn user_text(p: &[u8]) -> String {
    let t = text(p, &[19, 3, 1]);
    if t.is_empty() { text(p, &[19, 2]) } else { t }
}

fn parse_step(idx: i64, ty: i64, p: &[u8]) -> Step {
    let ts = int(p, &[5, 1, 1]);
    let item = match ty {
        14 => Item::User(user_text(p)),
        101 => Item::System(text(p, &[114, 1])),
        15 => Item::Model {
            thinking: text(p, &[20, 3]),
            text: text(p, &[20, 1]),
        },
        17 => Item::Error(format!(
            "{}\n{}",
            text(p, &[24, 3, 1]),
            text(p, &[24, 3, 2])
        )),
        _ if get(p, &[140]).is_some() => {
            let t = get(p, &[140]).unwrap();
            let args: Vec<(String, String)> = all(t, 1)
                .iter()
                .map(|kv| (text(kv, &[1]), text(kv, &[2]).to_string()))
                .collect();
            let arg = |k: &str| {
                args.iter()
                    .find(|(a, _)| a == k)
                    .map(|(_, v)| v.clone())
                    .unwrap_or_default()
            };
            let name = text(p, &[5, 4, 2]);
            let r = get(t, &[2, 3, 10, 3]);
            let cmd = (name == "run_command" || r.is_some()).then(|| Cmd {
                line: r
                    .map(|r| text(r, &[1]))
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| arg("CommandLine")),
                cwd: r.map(|r| text(r, &[2])).unwrap_or_else(|| arg("Cwd")),
                // int32 on the wire: negative codes arrive as 10-byte varints
                exit: r.and_then(|r| int(r, &[3])).map(|x| x as i32),
                status: text(t, &[2, 3, 5]),
                output: r
                    .map(|r| text(r, &[4]))
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| text(t, &[2, 1])),
            });
            Item::Tool {
                summary: arg("toolSummary"),
                output: text(t, &[2, 1]),
                name,
                args,
                cmd,
            }
        }
        _ => Item::Other(ty),
    };
    Step { idx, ts, item }
}

fn load(id: &str) -> Result<Vec<Step>, String> {
    let db = open(id)?;
    let mut q = db
        .prepare("select idx, step_type, step_payload from steps order by idx")
        .map_err(|e| e.to_string())?;
    let rows = q
        .query_map([], |r| {
            Ok(parse_step(
                r.get(0)?,
                r.get(1)?,
                &r.get::<_, Option<Vec<u8>>>(2)?.unwrap_or_default(),
            ))
        })
        .map_err(|e| e.to_string())?;
    rows.collect::<Result<_, _>>().map_err(|e| e.to_string())
}

// ---------- HTML ----------

fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Unix seconds -> "YYYY-MM-DD HH:MM:SS" UTC (Howard Hinnant's civil_from_days).
fn fmt_ts(t: u64) -> String {
    let (days, s) = ((t / 86400) as i64, t % 86400);
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + (m <= 2) as i64;
    format!(
        "{y:04}-{m:02}-{d:02} {:02}:{:02}:{:02}",
        s / 3600,
        s / 60 % 60,
        s % 60
    )
}

const CSS: &str = r#"
*{box-sizing:border-box}body{margin:0;font:14px/1.5 system-ui,sans-serif;background:#f6f6f4;color:#222}
header{padding:10px 16px;background:#222;color:#eee}header a{color:#9cf}
.wrap{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);height:calc(100vh - 44px)}
.col{overflow:auto;padding:12px 16px}.col+.col{border-left:2px solid #ccc;background:#1e1e1e;color:#ddd}
h2{margin:4px 0 10px;font-size:15px}
.s{margin:0 0 8px;padding:8px 10px;border-radius:6px;background:#fff;border-left:4px solid #bbb}
.user{border-color:#2a7}.model{border-color:#47c}.tool{border-color:#c90}.sys{border-color:#999;background:#eee}.err{border-color:#c33;background:#fee}
.meta{font-size:12px;color:#888}.meta a{color:#47c}
pre{margin:4px 0 0;white-space:pre-wrap;word-break:break-word;font:12.5px/1.45 ui-monospace,monospace}
.think{color:#777;font-style:italic}
.c{margin:0 0 12px;border:1px solid #444;border-radius:6px;overflow:hidden}
.c .h{padding:4px 8px;background:#333;font-size:12px;color:#aaa}.c .h a{color:#9cf}
.c .cmd{padding:6px 8px;background:#2b2b2b;color:#9f9;font-weight:bold}
.c .out{padding:6px 8px;max-height:400px;overflow:auto;color:#ddd}
.bad{color:#f77}.ok{color:#7d7}:target{outline:2px solid #f80}
summary{cursor:pointer;color:#666;font-size:12px}
table{border-collapse:collapse;background:#fff}td,th{padding:4px 10px;border-bottom:1px solid #ddd;text-align:left;vertical-align:top}
"#;

fn page(title: &str, body: &str) -> String {
    format!(
        "<!DOCTYPE html><html><head><meta charset=utf-8><title>{}</title><style>{CSS}</style></head><body>{body}</body></html>",
        esc(title)
    )
}

fn pre(s: &str) -> String {
    format!("<pre>{}</pre>", esc(s))
}

fn session_html(id: &str) -> Result<String, String> {
    let steps = load(id)?;
    let (mut tl, mut cmds, mut n_cmd) = (String::new(), String::new(), 0);
    for st in &steps {
        let (i, ts) = (st.idx, st.ts.map(fmt_ts).unwrap_or_default());
        let meta = |label: &str| format!("<div class=meta>#{i} · {label} · {ts}</div>");
        match &st.item {
            Item::User(t) => {
                let _ = write!(
                    tl,
                    "<div class='s user' id=s{i}>{}{}</div>",
                    meta("USER"),
                    pre(t)
                );
            }
            Item::System(t) => {
                let _ = write!(
                    tl,
                    "<div class='s sys' id=s{i}>{}<details><summary>message</summary>{}</details></div>",
                    meta("SYSTEM"),
                    pre(t)
                );
            }
            Item::Error(t) => {
                let _ = write!(
                    tl,
                    "<div class='s err' id=s{i}>{}{}</div>",
                    meta("ERROR"),
                    pre(t)
                );
            }
            Item::Other(ty) => {
                let _ = write!(
                    tl,
                    "<div class='s sys' id=s{i}>{}</div>",
                    meta(&format!("step_type {ty}"))
                );
            }
            Item::Model { thinking, text } => {
                if thinking.is_empty() && text.is_empty() {
                    continue;
                }
                let th = if thinking.is_empty() {
                    String::new()
                } else {
                    format!("<div class=think>{}</div>", pre(thinking))
                };
                let _ = write!(
                    tl,
                    "<div class='s model' id=s{i}>{}{th}{}</div>",
                    meta("MODEL"),
                    pre(text)
                );
            }
            Item::Tool {
                name,
                summary,
                args,
                output,
                cmd,
            } => {
                let link = if cmd.is_some() {
                    format!(" · <a href=#c{i}>→ command</a>")
                } else {
                    String::new()
                };
                let a: String = args
                    .iter()
                    .filter(|(k, _)| k != "toolSummary")
                    .map(|(k, v)| format!("{k} = {v}\n"))
                    .collect();
                let _ = write!(
                    tl,
                    "<div class='s tool' id=s{i}>{}<b>{}</b> {}<details><summary>args</summary>{}</details><details><summary>output ({} bytes)</summary>{}</details></div>",
                    meta(&format!("TOOL{link}")),
                    esc(name),
                    esc(summary),
                    pre(&a),
                    output.len(),
                    pre(output)
                );
                if let Some(c) = cmd {
                    n_cmd += 1;
                    let exit = match c.exit {
                        Some(0) => "<span class=ok>exit 0</span>".into(),
                        Some(x) => format!("<span class=bad>exit {x}</span>"),
                        None if c.status.is_empty() => "exit ?".into(),
                        None => format!("<span class=bad>{}</span>", esc(&c.status)),
                    };
                    let _ = write!(
                        cmds,
                        "<div class=c id=c{i}><div class=h><a href=#s{i}>#{i}</a> · {ts} · {exit} · {}</div><div class=cmd>{}</div><div class=out>{}</div></div>",
                        esc(&c.cwd),
                        pre(&format!("$ {}", c.line)),
                        pre(&c.output)
                    );
                }
            }
        }
    }
    Ok(page(
        id,
        &format!(
            "<header><a href=/>sessions</a> · {} · {} steps · {n_cmd} commands</header><div class=wrap><div class=col><h2>Conversation</h2>{tl}</div><div class=col><h2>Commands &amp; output</h2>{cmds}</div></div>",
            esc(id),
            steps.len()
        ),
    ))
}

/// (id, mtime secs, steps, first user message)
fn list() -> Vec<(String, u64, i64, String)> {
    let mut v: Vec<_> = std::fs::read_dir(data_dir().join("conversations")).into_iter().flatten().flatten()
        .filter_map(|e| {
            let id = e.file_name().to_str()?.strip_suffix(".db")?.to_string();
            let mt = e.metadata().ok()?.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs();
            let db = open(&id).ok()?;
            let n: i64 = db.query_row("select count(*) from steps", [], |r| r.get(0)).unwrap_or(0);
            let (ty, first): (i64, Vec<u8>) = db.query_row("select step_type, step_payload from steps where step_type in (14,101) order by idx limit 1", [], |r| Ok((r.get(0)?, r.get(1)?))).unwrap_or_default();
            let t = if ty == 14 { user_text(&first) } else { format!("[subagent] {}", text(&first, &[114, 2, 10, 1])) };
            let preview: String = t.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(120).collect();
            Some((id, mt, n, preview))
        })
        .collect();
    v.sort_by_key(|a| std::cmp::Reverse(a.1));
    v
}

fn index_html() -> String {
    let rows: String = list()
        .iter()
        .map(|(id, mt, n, p)| {
            format!(
                "<tr><td><a href=/s/{id}>{id}</a></td><td>{}</td><td>{n}</td><td>{}</td></tr>",
                fmt_ts(*mt),
                esc(p)
            )
        })
        .collect();
    page(
        "agy sessions",
        &format!(
            "<header>Antigravity sessions · {}</header><div style=padding:16px><table><tr><th>id</th><th>modified (UTC)</th><th>steps</th><th>first message</th></tr>{rows}</table></div>",
            esc(&data_dir().display().to_string())
        ),
    )
}

// ---------- server ----------

fn serve(addr: &str) -> std::io::Result<()> {
    let l = std::net::TcpListener::bind(addr)?;
    eprintln!("listening on http://{addr}");
    // ponytail: thread per connection, no keep-alive; fine for a local viewer.
    for s in l.incoming().flatten() {
        std::thread::spawn(move || handle(s));
    }
    Ok(())
}

fn handle(mut s: std::net::TcpStream) {
    let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(5)));
    let mut rd = BufReader::new(&s);
    let mut line = String::new();
    if rd.read_line(&mut line).unwrap_or(0) == 0 {
        return;
    }
    // drain headers so closing the socket doesn't RST a large response mid-flight
    let mut h = String::new();
    while rd.read_line(&mut h).is_ok_and(|n| n > 0) && !h.trim_end().is_empty() {
        h.clear();
    }
    let path = line.split_whitespace().nth(1).unwrap_or("/");
    let (code, body) = match path {
        "/" => ("200 OK", index_html()),
        p => match p.strip_prefix("/s/").map(session_html) {
            Some(Ok(h)) => ("200 OK", h),
            Some(Err(e)) => ("404 Not Found", page("error", &pre(&e))),
            None => ("404 Not Found", page("404", "not found")),
        },
    };
    let _ = write!(
        s,
        "HTTP/1.1 {code}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let r = match a.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["list"] => {
            let mut o = std::io::stdout().lock();
            for (id, mt, n, p) in list() { if writeln!(o, "{id}  {}  {n:>5}  {p}", fmt_ts(mt)).is_err() { break; } }
            Ok(())
        }
        ["html", id] => session_html(id).map(|h| print!("{h}")),
        ["html", id, out] => session_html(id).and_then(|h| std::fs::write(out, h).map_err(|e| e.to_string())),
        ["serve"] => serve("127.0.0.1:8787").map_err(|e| e.to_string()),
        ["serve", addr] => serve(addr).map_err(|e| e.to_string()),
        _ => Err("usage: agy-reader list | html <id> [out.html] | serve [addr]\n  data dir: $AGY_DIR or ~/.gemini/antigravity-cli".into()),
    };
    if let Err(e) = r {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks() {
        // 1: {2: "hi"}, 3: 150
        let msg = [0x0a, 0x04, 0x12, 0x02, b'h', b'i', 0x18, 0x96, 0x01];
        assert_eq!(text(&msg, &[1, 2]), "hi");
        assert_eq!(int(&msg, &[3]), Some(150));
        assert!(get(&msg, &[9]).is_none());
        assert!(fields(&[0x0a, 0x10]).is_none()); // truncated length
        assert_eq!(fmt_ts(0), "1970-01-01 00:00:00");
        assert_eq!(fmt_ts(1797233512), "2026-12-14 07:31:52");
        // -1 as int32 varint (10 bytes) -> field 3
        let neg = [
            0x18, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01,
        ];
        assert_eq!(int(&neg, &[3]).map(|x| x as i32), Some(-1));
        assert!(valid_id("5ce120f0-a0a6-4a64") && !valid_id("../x") && !valid_id(""));
    }
}
