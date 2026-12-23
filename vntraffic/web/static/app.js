'use strict';
const $ = (id) => document.getElementById(id);
const el = (tag, attrs = {}, kids = []) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) { if (k === 'text') e.textContent = v; else e.setAttribute(k, v); }
  (Array.isArray(kids) ? kids : [kids]).forEach((c) => e.append(c));
  return e;
};
const WRITE = { 'X-Traffic': '1' };          // tiêu đề bắt buộc cho yêu cầu ghi (chống CSRF)
let legend = {};
const tiles = new Map();
const pg = { page: 1, per: 12, sid: 0 };

function say(text, kind) { const m = $('msg'); m.textContent = text; m.className = 'msg ' + (kind || ''); }
function opts() {
  return {
    detector: $('o-detector').value, enhance: $('o-enhance').value, imgsz: $('o-imgsz').value,
    plates: $('o-plates').checked, body_number: $('o-body').checked, flow: $('o-flow').value, redlight: $('o-redlight').checked, refine: $('o-refine').checked, deblur: $('o-deblur').checked, ai_sr: $('o-ai').checked,
    loop: $('o-loop').checked, realtime: $('o-rt').checked,
  };
}
function form(extra) {
  const f = new FormData();
  for (const [k, v] of Object.entries({ ...opts(), ...extra })) f.append(k, String(v));
  return f;
}
async function send(url, body, btn) {
  btn.disabled = true; say('Đang xử lý...');
  try {
    const r = await fetch(url, { method: 'POST', body, headers: WRITE });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) { say(j.detail || ('Lỗi ' + r.status), 'err'); return; }
    const errs = (j.errors || []).map((e) => e.nguon + ': ' + e.loi);
    if (errs.length) say(errs.join(' | '), 'err'); else say('Đã thêm ' + (j.added || []).length + ' nguồn', 'ok');
    refresh();
  } catch (e) { say('Không kết nối được máy chủ', 'err'); } finally { btn.disabled = false; }
}

document.querySelectorAll('.tab').forEach((b) => b.addEventListener('click', () => {
  document.querySelectorAll('.tab').forEach((x) => x.classList.toggle('on', x === b));
  ['link', 'upload', 'demo'].forEach((t) => $('pane-' + t).classList.toggle('hide', t !== b.dataset.tab));
}));
$('btn-logout').addEventListener('click', async () => { await fetch('/api/logout', { method: 'POST', headers: WRITE }); location.href = '/login'; });
$('btn-add').addEventListener('click', () => send('/api/sources', form({ value: $('src').value, name: $('name').value }), $('btn-add')));
$('btn-demo').addEventListener('click', () => send('/api/demo', form({ n: $('demo-n').value }), $('btn-demo')));
$('btn-up').addEventListener('click', () => {
  const files = $('file').files;
  if (!files.length) { say('Chưa chọn video', 'err'); return; }
  const f = form({}); for (const x of files) f.append('files', x);
  send('/api/upload', f, $('btn-up'));
});
const drop = $('drop');
['dragover', 'dragenter'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
const chosen = () => { $('file-count').textContent = $('file').files.length ? $('file').files.length + ' video đã chọn' : ''; };
drop.addEventListener('drop', (e) => { $('file').files = e.dataTransfer.files; chosen(); });
$('file').addEventListener('change', chosen);

/* Số cột theo số luồng: 1 luồng to hết cỡ, nhiều luồng thì chia đều dần */
const colsFor = (n) => (n <= 1 ? 1 : n === 2 ? 2 : n === 3 ? 3 : n === 4 ? 2 : n <= 9 ? 3 : 4);

const info = (text) => el('span', { class: 'i', tabindex: '0', 'aria-label': text }, ['i', el('span', { class: 'tip', role: 'tooltip', text })]);
document.querySelectorAll('.i').forEach((i) => i.setAttribute('aria-label', i.querySelector('.tip').textContent));
/* Tooltip mở sang phải; icon nằm nửa phải màn hình thì lật sang trái để không bị cắt mép */
const placeTip = (e) => { const i = e.target.closest && e.target.closest('.i'); if (i) i.classList.toggle('flip', i.getBoundingClientRect().left > window.innerWidth * 0.5); };
document.addEventListener('mouseover', placeTip);
document.addEventListener('focusin', placeTip);
function kv(o) { const e = Object.entries(o || {}); return e.length ? e.map(([k, v]) => k + ' ' + v).join(', ') : 'chưa có'; }
function setRow(t, key, label, value, tip, href) {
  let r = t.rows.get(key);
  if (!r) {
    const td = el('td');
    r = { tr: el('tr', {}, [el('td', {}, tip ? [label, info(tip)] : label), td]), td };
    t.rows.set(key, r); t.rep.append(r.tr);
  }
  if (href) {
    if (r.td.firstElementChild?.getAttribute('href') !== href) {
      r.td.replaceChildren(el('a', { href, target: '_blank', rel: 'noopener', text: value }));
    }
  } else if (r.td.textContent !== value) {
    r.td.textContent = value;
  }
  return key;
}

/* Điểm bấm trên ảnh (đã tính phần viền đen do giữ tỉ lệ) đổi thành tỉ lệ 0..1 của khung hình */
function imgPoint(img, e) {
  const r = img.getBoundingClientRect(), nw = img.naturalWidth, nh = img.naturalHeight;
  if (!nw || !nh) return null;
  const sc = Math.min(r.width / nw, r.height / nh), dw = nw * sc, dh = nh * sc;
  const x = (e.clientX - r.left - (r.width - dw) / 2) / dw, y = (e.clientY - r.top - (r.height - dh) / 2) / dh;
  return x < 0 || x > 1 || y < 0 || y > 1 ? null : [x, y];
}
/* Nhớ đèn và vạch lần trước: camera thường giống nhau giữa các luồng, luồng mới tự dùng lại, khỏi chọn lại từng luồng */
const SAVED = 'vntraffic.signal';
const loadSaved = () => { try { return JSON.parse(localStorage.getItem(SAVED) || '{}'); } catch (e) { return {}; } };
function remember(fields) {
  const sv = loadSaved();
  for (const k of ['light', 'line', 'schedule']) if (k in fields) { if (fields[k] === '-') delete sv[k]; else sv[k] = fields[k]; }
  try { localStorage.setItem(SAVED, JSON.stringify(sv)); } catch (e) { /* bỏ qua */ }
}
async function sendSignal(t, fields, okMsg) {
  const f = new FormData();
  for (const [k, v] of Object.entries(fields)) f.append(k, v);
  try {
    const r = await fetch('/api/sources/' + t.sid + '/signal', { method: 'POST', body: f, headers: WRITE });
    const j = await r.json().catch(() => ({}));
    if (r.ok) remember(fields);
    t.hint.textContent = r.ok ? (okMsg || 'Đã lưu.') : (j.detail || 'Lỗi ' + r.status);
  } catch (e) { t.hint.textContent = 'Không kết nối được máy chủ'; }
}
const fix = (p) => p[0].toFixed(4) + ',' + p[1].toFixed(4);
function makeSignalBar(t) {
  const btn = (text, fn) => { const b = el('button', { type: 'button', text }); b.addEventListener('click', fn); return b; };
  t.hint = el('span', { class: 'meta' });
  t.guide = el('div', { class: 'guide hide' });
  const sched = el('input', { type: 'text', placeholder: '0-35, 60-95', 'aria-label': 'Lịch đèn đỏ theo giây' });
  const manual = el('select', { 'aria-label': 'Đèn thủ công' }, [el('option', { value: '', text: 'Đèn: tự nhận' }), el('option', { value: 'do', text: 'Đèn: đỏ' }), el('option', { value: 'xanh', text: 'Đèn: xanh' })]);
  const mode = (m, msg) => { t.mode = m; t.pts = []; t.img.classList.toggle('pick', !!m); t.guide.classList.add('hide'); t.hint.textContent = msg; };
  manual.addEventListener('change', () => sendSignal(t, { manual: manual.value || '-' }));
  t.img.addEventListener('mousemove', (e) => {                    // đường gióng theo chuột khi chọn vạch ngang
    if (t.mode !== 'hline' || !imgPoint(t.img, e)) { t.guide.classList.add('hide'); return; }
    t.guide.classList.remove('hide'); t.guide.style.top = (e.clientY - t.img.parentElement.getBoundingClientRect().top) + 'px';
  });
  t.img.addEventListener('mouseleave', () => t.guide.classList.add('hide'));
  t.img.addEventListener('click', (e) => {
    if (!t.mode) return;
    const p = imgPoint(t.img, e);
    if (!p) return;
    if (t.mode === 'light') { sendSignal(t, { light: fix(p) }); mode(null, ''); return; }
    if (t.mode === 'hline') { sendSignal(t, { line: fix([0.02, p[1]]) + ',' + fix([0.98, p[1]]) }); mode(null, ''); return; }
    t.pts.push(p);
    if (t.pts.length === 1) { t.hint.textContent = 'Bấm điểm thứ hai của vạch dừng (xe đi lên qua vạch thì bị tính).'; return; }
    sendSignal(t, { line: t.pts.map(fix).join(',') }); mode(null, '');
  });
  const applyAll = () => {
    const c = t.cfg || {}, f = {};
    for (const k of ['light', 'line', 'schedule']) if (c[k]) f[k] = c[k];
    if (!Object.keys(f).length) { t.hint.textContent = 'Luồng này chưa có đèn hoặc vạch để áp cho luồng khác.'; return; }
    let n = 0;
    for (const o of tiles.values()) if (o !== t && o.rl) { sendSignal(o, f, 'Đã áp từ luồng khác.'); n++; }
    t.hint.textContent = n ? 'Đã áp cho ' + n + ' luồng khác.' : 'Không có luồng nào khác bật bắt vượt đèn đỏ.';
  };
  return el('div', { class: 'sig hide' }, [
    btn('Chọn vị trí đèn', () => mode('light', 'Bấm vào giữa hộp đèn tín hiệu trên khung video.')),
    btn('Vạch dừng ngang (1 bấm)', () => mode('hline', 'Rê chuột tới vị trí vạch dừng rồi bấm 1 lần (vạch chạy ngang cả khung).')),
    btn('Vạch chéo (2 bấm)', () => mode('line', 'Bấm điểm thứ nhất của vạch dừng trên khung video.')),
    btn('Áp cho mọi luồng', applyAll),
    sched, btn('Đặt lịch đỏ', () => sendSignal(t, { schedule: sched.value.trim() || '-' })), manual,
    btn('Bỏ đèn và vạch', () => { sched.value = ''; manual.value = ''; sendSignal(t, { light: '-', line: '-', schedule: '-', manual: '-' }); }), t.hint]);
}

function makeTile(s) {
  const img = el('img', { alt: 'Khung hình trực tiếp' });
  const nm = el('span', { class: 'nm' }), st = el('span', { class: 'st' }), fps = el('span', {});
  const x = el('button', { type: 'button', text: 'Gỡ' });
  const rep = el('table', { class: 'rep' });
  const t = { img, rows: new Map(), alive: true, idle: false, sid: s.sid, mode: null, pts: [] };
  t.sig = makeSignalBar(t);
  const root = el('div', { class: 'tile' }, [el('div', { class: 'tile-head' }, [nm, st, fps, x]), el('div', { class: 'screen' }, [img, t.guide]), t.sig, rep]);
  Object.assign(t, { root, nm, st, fps, rep });
  x.addEventListener('click', async () => { await fetch('/api/sources/' + s.sid, { method: 'DELETE', headers: WRITE }); refresh(); });
  const loop = () => {
    if (!t.alive) return;
    img.onload = () => setTimeout(loop, t.idle ? 2000 : 80);      // luồng đã xong hoặc lỗi thì hỏi thưa hơn
    img.onerror = () => setTimeout(loop, 600);
    img.src = '/frame/' + s.sid + '?t=' + Date.now();
  };
  loop();
  return t;
}
const STATUS = { running: 'đang chạy', finished: 'đã xong', stopped: 'đã dừng', error: 'lỗi', starting: 'đang khởi động' };
function updateTile(t, s) {
  t.nm.textContent = s.name; t.nm.title = s.name;
  t.st.textContent = (STATUS[s.status] || s.status); t.st.className = 'st ' + s.status;
  t.fps.textContent = s.fps + ' FPS';
  t.idle = ['finished', 'stopped', 'error'].includes(s.status);
  const tn = s.tang_net || {};
  const keep = [
    setRow(t, 'in', 'Trong khung', kv(s.trong_khung)),
    setRow(t, 'all', 'Tổng đã thấy', kv(s.xe_theo_loai)),
    setRow(t, 'cross', 'Qua vạch', kv(s.qua_vach)),
  ];
  if (s.so_bien !== undefined) keep.push(setRow(t, 'plate', 'Biển', s.so_bien + ' đọc được, ' + s.so_bien_chup + ' đã chụp' + (s.bien_gan_nhat ? ', gần nhất ' + s.bien_gan_nhat : '')));
  if (tn.do_net !== undefined) {
    keep.push(setRow(t, 'enh', 'Tăng nét', 'độ nét ' + tn.do_net + ', sáng ' + tn.do_sang + (tn.applied.length ? ', đang sửa: ' + tn.applied.join(', ') : ', khung đạt, không cần sửa'),
      'Độ nét cao là ảnh nét. Hệ thống đo từng khung và chỉ sửa độ sáng, tương phản hoặc độ nét khi thấy cần.'));
  }
  const rl = !!(s.tuy_chon && s.tuy_chon.redlight);
  t.sig.classList.toggle('hide', !rl);
  t.rl = rl; t.cfg = s.den_cau_hinh || {};
  if (rl && !t.auto && s.status === 'running') {                     // luồng mới: tự dùng lại đèn và vạch lần trước (nếu chưa cấu hình gì)
    t.auto = true;
    const c = t.cfg, sv = loadSaved();
    if (!c.line && !c.light && !c.schedule && !c.manual && Object.keys(sv).length) sendSignal(t, sv, 'Đã dùng lại đèn và vạch lần trước (bấm "Bỏ đèn và vạch" nếu không muốn).');
  }
  if (rl) {
    const c = s.den_cau_hinh || {};
    keep.push(setRow(t, 'den', 'Đèn tín hiệu', s.den || 'chưa cấu hình: ' + (c.line ? '' : 'vẽ vạch dừng; ') + (c.light || c.schedule || c.manual ? '' : 'chọn vị trí đèn hoặc đặt lịch đỏ'),
      'Màu đèn nhận được và nguồn tín hiệu đang dùng (nhìn đèn, lịch, thủ công). Chỉ khi đèn đỏ và xe cắt vạch dừng theo chiều tiến mới tính vượt đèn đỏ.'));
    keep.push(setRow(t, 'red', 'Vượt đèn đỏ', kv(s.vuot_den_do)));
  }
  if (s.nguoc_chieu !== undefined) {
    keep.push(setRow(t, 'wrong', 'Đi ngược chiều', s.nguoc_chieu + ' xe',
      'Chỉ dùng trên đường một chiều hoặc khi camera nhìn một chiều xe chạy. Chế độ tự học cần ít nhất 12 xe để xác định chiều chủ đạo.'));
  }
  if (s.anh_nguoc_chieu) {
    keep.push(setRow(t, 'wrong-image', 'Ảnh bằng chứng', 'Xem ảnh gần nhất', undefined, s.anh_nguoc_chieu));
  }
  if (s.loi_anh_nguoc_chieu) {
    keep.push(setRow(t, 'wrong-image-error', 'Ảnh bằng chứng', 'Chưa ghi được ảnh. Kiểm tra ổ đĩa và quyền ghi.'));
  }
  if (s.bo_khung) {
    keep.push(setRow(t, 'skip', 'Đã bỏ khung', s.bo_khung + ' khung (' + Math.round(100 * s.bo_khung / Math.max(s.frames, 1)) + '%)',
      'Máy không theo kịp tốc độ thật nên bỏ bớt khung để video chạy đúng tốc độ. Bỏ chọn "Phát tốc độ thật" để phân tích đủ mọi khung.'));
  }
  if (s.reconnects) keep.push(setRow(t, 'rec', 'Kết nối lại', s.reconnects + ' lần'));
  if (s.error) keep.push(setRow(t, 'err', 'Lỗi', s.error));
  for (const [k, r] of [...t.rows]) if (!keep.includes(k)) { r.tr.remove(); t.rows.delete(k); }
}

function renderSummary(stats) {
  const names = Object.keys(stats.xe_theo_loai);
  const head = [el('th', { text: 'Tổng xe' })];
  const body = [el('td', { text: String(stats.tong_xe) })];
  if (stats.so_bien !== undefined) { head.push(el('th', { text: 'Biển đọc được' })); body.push(el('td', { text: String(stats.so_bien) })); }
  names.forEach((n) => {
    const sw = el('span', { class: 'sw' }); sw.style.background = legend[n] || '#888';   // CSSOM: được CSP cho phép
    head.push(el('th', {}, [sw, n])); body.push(el('td', { text: String(stats.xe_theo_loai[n]) }));
  });
  $('summary').replaceChildren(el('table', {}, [el('thead', {}, el('tr', {}, head)), el('tbody', {}, el('tr', {}, body))]));
}

async function refresh() {
  let st;
  try {
    const r = await fetch('/api/status');
    if (r.status === 401) { location.href = '/login'; return; }
    st = await r.json();
  } catch (e) { return; }
  $('samples').textContent = (st.samples || []).join(', ') || 'chưa có file trong data/samples';
  const seen = new Set();
  st.sources.forEach((s) => {
    seen.add(s.sid);
    if (!tiles.has(s.sid)) { const t = makeTile(s); tiles.set(s.sid, t); $('grid').append(t.root); }
    updateTile(tiles.get(s.sid), s);
  });
  for (const [sid, t] of [...tiles]) if (!seen.has(sid)) { t.alive = false; t.root.remove(); tiles.delete(sid); }
  $('grid').className = 'grid cols-' + colsFor(tiles.size);
  $('empty').classList.toggle('hide', st.sources.length > 0);
  renderSummary(st.stats);
  const sel = $('p-sid'), cur = sel.value;
  const want = ['0', ...st.sources.map((s) => String(s.sid))];
  if (pg.sid !== 0 && !want.includes(String(pg.sid))) { pg.sid = 0; pg.page = 1; refreshPlates(); }
  if (want.join() !== [...sel.options].map((o) => o.value).join()) {
    sel.replaceChildren(...want.map((v, i) => el('option', { value: v, text: i ? ((st.sources.find((s) => String(s.sid) === v) || {}).name + ' #' + v) : 'Tất cả' })));
    sel.value = want.includes(cur) ? cur : '0';
  }
}

const pagers = ['pager-top', 'pager-bottom'].map((id) => {
  const prev = el('button', { type: 'button', text: 'Trang trước' }), next = el('button', { type: 'button', text: 'Trang sau' }), label = el('span');
  prev.addEventListener('click', () => { pg.page = Math.max(1, pg.page - 1); refreshPlates(); });
  next.addEventListener('click', () => { pg.page += 1; refreshPlates(); });            // máy chủ kẹp về trang cuối
  $(id).append(prev, label, next);
  return { prev, next, label };
});
function renderPager(p) {                                                          // cập nhật tại chỗ, nút không bị dựng lại nên giữ focus
  for (const g of pagers) {
    g.label.textContent = ' Trang ' + p.page + ' / ' + p.pages + ' (' + p.total + ' xe) ';
    g.prev.disabled = p.page <= 1; g.next.disabled = p.page >= p.pages;
  }
}
function plateCard(p) {
  const fig = (src, cap) => src ? el('figure', {}, [el('img', { src, alt: cap, loading: 'lazy' }), el('figcaption', { text: cap })]) : '';
  const imgs = [fig(p.image, 'làm nét' + (p.fused_n > 1 ? ' (' + p.fused_n + ' khung)' : '')), fig(p.image_den_do_canh, 'cảnh vượt đèn đỏ'), fig(p.image_den_do_xe, 'xe vượt đèn'), fig(p.image_raw, 'gốc'), fig(p.image_thung, 'số sơn thùng'), fig(p.image_car, 'xe'), fig(p.image_ai, 'AI')].filter(Boolean);
  return el('div', { class: 'pc' }, [
    el('div', { class: p.bien_so || p.bien_thung ? 'pl' : 'pl none', text: p.bien_so || (p.bien_thung ? 'số thùng ' + p.bien_thung : 'chưa đọc được') }),
    p.nguoc_chieu ? el('div', { class: 'flag', text: 'Đi ngược chiều' }) : '',
    p.vuot_den_do ? el('div', { class: 'flag den', text: 'Vượt đèn đỏ' + (p.thoi_diem_vuot_s !== null ? ' lúc ' + p.thoi_diem_vuot_s + ' s' : '') }) : '',
    el('div', { class: 'imgs' }, imgs),
    el('p', { class: 'meta', text: p.loai + ' - ' + p.source + ' - ID ' + p.track_id + ' - ' + p.time }),
    el('p', { class: 'meta', text: 'biển rộng ' + p.rong_px + ' px, thấy ' + p.so_lan_thay + ' lần' + (p.bien_so ? ', tin cậy ' + p.conf : '') + (p.ocr_tho ? ', OCR thô ' + p.ocr_tho : '') + (p.bien_thung && p.bien_so ? ', số sơn thùng ' + p.bien_thung + (p.bien_thung === p.bien_so ? ' (khớp biển)' : ' (khác biển)') : '') }),
  ]);
}
async function refreshPlates() {
  try {
    const r = await fetch('/api/plates?page=' + pg.page + '&per_page=' + pg.per + '&sid=' + pg.sid);
    const p = await r.json();
    pg.page = p.page;
    $('plate-sec').classList.toggle('hide', p.total === 0 && pg.sid === 0);      // chưa có biển nào thì ẩn cả mục; đang lọc theo luồng thì vẫn hiện để đổi lại "Tất cả"
    const sig = p.page + '|' + p.items.map((i) => i.sid + ':' + i.track_id + ':' + i.ver + ':' + i.bien_so + ':' + i.bien_thung + ':' + i.nguoc_chieu + ':' + i.vuot_den_do + ':' + i.loai).join(',');
    if (sig !== pg.sig) { pg.sig = sig; $('plates').replaceChildren(...p.items.map(plateCard)); }     // không dựng lại khi không đổi
    renderPager(p);
  } catch (e) { /* bỏ qua */ }
}
$('p-sid').addEventListener('change', () => { pg.sid = Number($('p-sid').value); pg.page = 1; refreshPlates(); });
$('p-per').addEventListener('change', () => { pg.per = Number($('p-per').value); pg.page = 1; refreshPlates(); });

(async () => {
  try { (await (await fetch('/api/classes')).json()).forEach((c) => { legend[c.name] = c.color; }); } catch (e) { /* bỏ qua */ }
  refresh(); refreshPlates();
  setInterval(refresh, 1500); setInterval(refreshPlates, 3000);
})();
