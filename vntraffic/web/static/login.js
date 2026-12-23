'use strict';
document.getElementById('login').addEventListener('submit', async (e) => {
  e.preventDefault();
  const msg = document.getElementById('msg');
  msg.textContent = '';
  try {
    const r = await fetch('/api/login', { method: 'POST', body: new FormData(e.target), headers: { 'X-Traffic': '1' } });
    if (r.ok) { location.href = '/'; return; }
    msg.textContent = (await r.json().catch(() => ({}))).detail || ('Lỗi ' + r.status);
  } catch (err) { msg.textContent = 'Không kết nối được máy chủ'; }
  msg.className = 'msg err';
});
