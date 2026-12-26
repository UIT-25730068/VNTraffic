"""Kiểm thử bảo mật và thẻ biển số phân trang của lớp web. Không cần model hay video, chỉ cần fastapi + httpx.

Chạy từ thư mục gốc repo:  python -m unittest tests.test_web_security -v   (hoặc python tests/test_web_security.py)
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from vntraffic.web.app import create_app
from vntraffic.web.hub import Hub

AUTH = ('admin', 'matkhau-thu-nghiem')
WRITE = {'X-Traffic': '1'}


def fake_worker(sid):
    """Nguồn giả: đủ thuộc tính để Hub gỡ nguồn và gom thống kê, không mở video."""
    return SimpleNamespace(status='running', source=f'giả-{sid}', stop=lambda: None, join=lambda timeout=None: None,
                           info=lambda: {'sid': sid, 'xe_theo_loai': {}}, jpeg=None)


def login(c, user=AUTH[0], password=AUTH[1]):
    return c.post('/api/login', data={'username': user, 'password': password}, headers=WRITE)


def make_client(auth=AUTH, hosts=None, allow_private=False, max_upload_mb=1, logged_in=True):
    hub = Hub(allow_private_urls=allow_private)
    app = create_app(hub, auth, False, max_upload_mb, hosts)
    c = TestClient(app, base_url='http://127.0.0.1')
    if auth and logged_in:
        assert login(c).status_code == 200
    return hub, c


class AuthTests(unittest.TestCase):
    def setUp(self):
        self.hub, self.c = make_client(logged_in=False)

    def test_chua_dang_nhap_bi_chan(self):
        self.assertEqual(self.c.get('/api/status').status_code, 401)
        self.assertEqual(self.c.get('/api/plates.csv').status_code, 401)
        r = self.c.get('/', follow_redirects=False)
        self.assertEqual((r.status_code, r.headers['location']), (303, '/login'))

    def test_trang_cong_khai(self):
        for p in ('/api/health', '/login', '/static/login.js'):
            self.assertEqual(self.c.get(p).status_code, 200, p)

    def test_sai_mat_khau(self):
        self.assertEqual(login(self.c, password='sai').status_code, 401)
        self.assertEqual(login(self.c, user='khac').status_code, 401)
        self.assertEqual(self.c.get('/api/status').status_code, 401)

    def test_dang_nhap_roi_dang_xuat(self):
        cookie = login(self.c).headers['set-cookie'].lower()
        self.assertIn('httponly', cookie)
        self.assertIn('samesite=strict', cookie)
        self.assertEqual(self.c.get('/api/status').status_code, 200)
        token = self.c.cookies['vnt_session']
        self.assertEqual(self.c.post('/api/logout', headers=WRITE).status_code, 200)
        self.c.cookies.set('vnt_session', token)                       # cookie cũ dùng lại cũng không được
        self.assertEqual(self.c.get('/api/status').status_code, 401)

    def test_phien_het_han(self):
        login(self.c)
        sessions = self.c.app.state.sessions
        for token in sessions:
            sessions[token] = 0
        self.assertEqual(self.c.get('/api/status').status_code, 401)

    def test_dang_nhap_tu_trang_khac_bi_chan(self):
        r = self.c.post('/api/login', data={'username': AUTH[0], 'password': AUTH[1]})     # thiếu X-Traffic
        self.assertEqual(r.status_code, 403)

    def test_host_gia_duong_dan_khong_qua_mat_duoc(self):
        self.assertEqual(self.c.get('/api/status', headers={'Host': '127.0.0.1/static/?'}).status_code, 401)

    def test_khoa_sau_nhieu_lan_sai(self):
        for _ in range(10):
            self.assertEqual(login(self.c, password='sai').status_code, 401)
        self.assertEqual(login(self.c).status_code, 429)               # đang khoá thì mật khẩu đúng cũng chưa vào

    def test_khong_dat_mat_khau_thi_mo(self):
        _, c = make_client(auth=None)
        self.assertEqual(c.get('/api/status').status_code, 200)


class CsrfTests(unittest.TestCase):
    def setUp(self):
        self.hub, self.c = make_client()

    def post(self, headers=None, **kw):
        return self.c.post('/api/sources', data={'value': ''}, headers=headers or {}, **kw)

    def test_thieu_x_traffic(self):
        self.assertEqual(self.post().status_code, 403)

    def test_xoa_thieu_x_traffic(self):
        self.assertEqual(self.c.delete('/api/sources/1').status_code, 403)

    def test_origin_la_trang_khac(self):
        self.assertEqual(self.post({**WRITE, 'Origin': 'http://evil.example'}).status_code, 403)

    def test_origin_null(self):
        self.assertEqual(self.post({**WRITE, 'Origin': 'null'}).status_code, 403)

    def test_sec_fetch_site_cross(self):
        self.assertEqual(self.post({**WRITE, 'Sec-Fetch-Site': 'cross-site'}).status_code, 403)

    def test_cung_nguon_di_qua(self):
        r = self.post({**WRITE, 'Origin': 'http://127.0.0.1', 'Sec-Fetch-Site': 'same-origin'})
        self.assertEqual(r.status_code, 422)             # qua được lớp chống CSRF, rớt ở bước kiểm tra form (nguồn rỗng)

    def test_get_khong_can_x_traffic(self):
        self.assertEqual(self.c.get('/api/classes').status_code, 200)


class HostAndHeaderTests(unittest.TestCase):
    def test_host_la_bi_chan(self):
        hub = Hub()
        c = TestClient(create_app(hub, AUTH, False, 1, {'127.0.0.1'}), base_url='http://evil.example')
        self.assertEqual(c.get('/api/status').status_code, 400)

    def test_tieu_de_bao_mat(self):
        _, c = make_client()
        h = c.get('/').headers
        self.assertIn("script-src 'self'", h['content-security-policy'])
        self.assertEqual(h['x-content-type-options'], 'nosniff')
        self.assertEqual(h['cache-control'], 'no-store')

    def test_loi_cung_co_tieu_de_bao_mat(self):
        _, c = make_client(logged_in=False)
        h = c.get('/api/status').headers                 # 401 vẫn phải có CSP
        self.assertIn('content-security-policy', h)


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.hub, self.c = make_client(max_upload_mb=1)

    def up(self, headers):
        return self.c.post('/api/upload', content=b'x', headers={**WRITE, **headers})

    def test_thieu_content_length(self):
        r = self.c.post('/api/upload', headers={**WRITE, 'Content-Length': ''})
        self.assertEqual(r.status_code, 411)

    def test_content_length_khong_phai_so(self):
        self.assertEqual(self.up({'Content-Length': 'abc'}).status_code, 411)

    def test_content_length_am(self):
        self.assertEqual(self.up({'Content-Length': '-5'}).status_code, 411)
        self.assertEqual(self.up({'Content-Length': b'\xb2'}).status_code, 411)         # chữ số kiểu Unicode không phải số

    def test_qua_lon(self):
        self.assertEqual(self.up({'Content-Length': str(10 << 20)}).status_code, 413)

    def test_sai_dinh_dang(self):
        r = self.c.post('/api/upload', files={'files': ('a.exe', b'MZ', 'application/octet-stream')}, headers=WRITE)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()['added'], [])
        self.assertIn('Định dạng không hỗ trợ', r.json()['errors'][0]['loi'])


class SsrfTests(unittest.TestCase):
    def add(self, url, allow_private=False):
        hub, c = make_client(allow_private=allow_private)
        r = c.post('/api/sources', data={'value': url}, headers=WRITE)
        self.assertEqual(r.status_code, 200)
        return r.json()

    def assertBlocked(self, url, allow_private=False):
        j = self.add(url, allow_private)
        self.assertEqual(j['added'], [], url)
        self.assertEqual(len(j['errors']), 1, url)

    def test_metadata_dam_may(self):
        self.assertBlocked('http://169.254.169.254/latest/meta-data/')

    def test_metadata_van_chan_khi_cho_phep_noi_bo(self):
        self.assertBlocked('http://169.254.169.254/latest/meta-data/', allow_private=True)
        self.assertBlocked('http://[::ffff:a9fe:a9fe]/', allow_private=True)         # IPv4 169.254.169.254 giấu trong IPv6
        self.assertBlocked('http://[64:ff9b::a9fe:a9fe]/', allow_private=True)       # NAT64

    def test_loopback_va_mang_noi_bo(self):
        for u in ('http://127.0.0.1/a.mp4', 'rtsp://localhost/stream', 'http://10.0.0.5/a.mp4', 'http://192.168.1.2/a.mp4',
                  'http://[::1]/a.mp4', 'http://100.64.0.1/a.mp4'):
            with self.subTest(u):
                self.assertBlocked(u)

    def test_ip_viet_kieu_la(self):
        for u in ('http://2130706433/a.mp4', 'http://0x7f000001/a.mp4', 'http://127.1/a.mp4'):
            with self.subTest(u):                        # kiểu số bát phân 0177.0.0.1 tuỳ hệ điều hành, FFmpeg và bộ kiểm tra dùng chung 1 bộ phân giải nên khớp nhau
                self.assertBlocked(u)

    def test_giao_thuc_la(self):
        for u in ('file:///etc/passwd', 'ftp://127.0.0.1/a.mp4', 'gopher://127.0.0.1/', 'javascript:alert(1)'):
            with self.subTest(u):
                self.assertBlocked(u)

    def test_cho_phep_camera_lan_khi_bat_co(self):
        j = self.add('http://127.0.0.1:9/a.mp4', allow_private=True)                 # qua kiểm tra địa chỉ, rớt vì không có máy chủ
        self.assertNotIn('nội bộ', ' '.join(e['loi'] for e in j['errors']))

    def test_file_ngoai_thu_muc_data(self):
        for p in ('/etc/passwd', '../../../etc/passwd', 'vntraffic/web/app.py'):
            self.assertBlocked(p)

    def test_duong_dan_out_khong_thoat_ra(self):
        _, c = make_client()
        for p in ('/out/../../etc/passwd', '/out/%2e%2e/%2e%2e/etc/passwd', '/out//etc/passwd', '/out/x.csv'):
            self.assertEqual(c.get(p).status_code, 404, p)


class PlateBoardTests(unittest.TestCase):
    def setUp(self):
        self.hub, self.c = make_client(auth=None)
        for sid in (1, 2):
            self.hub.workers[sid] = fake_worker(sid)
        for i in range(30):
            sid = 1 if i < 20 else 2
            self.hub.upsert_plate(f'{sid}:{i}', {'sid': sid, 'track_id': i, 'bien_so': f'59A-{i:05d}', 'loai': 'Xe máy',
                                                 'source': f'nguồn {sid}', 'time': '10:00:00'})

    def page(self, **q):
        return self.c.get('/api/plates', params=q).json()

    def test_phan_trang(self):
        p = self.page(page=1, per_page=12)
        self.assertEqual((p['total'], p['pages'], len(p['items'])), (30, 3, 12))
        self.assertEqual(len(self.page(page=3, per_page=12)['items']), 6)

    def test_moi_nhat_len_dau(self):
        self.assertEqual(self.page(page=1, per_page=8)['items'][0]['track_id'], 29)

    def test_trang_vuot_thi_kep_ve_trang_cuoi(self):
        p = self.page(page=999, per_page=12)
        self.assertEqual((p['page'], len(p['items'])), (3, 6))

    def test_loc_theo_luong(self):
        p = self.page(sid=2, per_page=12)
        self.assertEqual((p['total'], p['pages']), (10, 1))
        self.assertTrue(all(i['sid'] == 2 for i in p['items']))

    def test_tham_so_sai(self):
        for q in ({'page': 0}, {'per_page': 0}, {'per_page': 49}, {'page': 100001}, {'sid': -1}, {'page': 'abc'}):
            self.assertEqual(self.c.get('/api/plates', params=q).status_code, 422, q)

    def test_go_luong_thi_go_the(self):
        self.hub.remove_source(2)
        self.assertEqual(self.page(per_page=48)['total'], 20)

    def test_khong_luu_the_cua_luong_da_go(self):
        self.hub.upsert_plate('9:1', {'sid': 9, 'track_id': 1})
        self.assertEqual(self.page(per_page=48)['total'], 30)

    def test_gioi_han_200_the(self):
        for i in range(300):
            self.hub.upsert_plate(f'1:x{i}', {'sid': 1, 'track_id': 1000 + i})
        self.assertEqual(self.page(per_page=48)['total'], 200)

    def test_csv_chong_cong_thuc(self):
        self.hub.upsert_plate('1:evil', {'sid': 1, 'track_id': 99, 'bien_so': '=HYPERLINK("http://evil")', 'loai': '+cmd'})
        text = self.c.get('/api/plates.csv').content.decode('utf-8-sig')
        self.assertIn("'=HYPERLINK", text)
        self.assertIn("'+cmd", text)
        self.assertNotIn(',=HYPERLINK', text)


class DemoLoopTests(unittest.TestCase):
    """Tab "Video mẫu": chỉ phát lặp khi người dùng tích "Phát lặp" (trước đây luôn bị ép phát lặp)."""

    def loop_passed(self, **data):
        hub, c = make_client()
        calls = []

        def add_source(value, name='', realtime=False, loop=False, options=None, allow_any_file=False):
            calls.append(loop)
            return SimpleNamespace(info=lambda: {'sid': len(calls)})

        hub.demo_sources = lambda n=4: ['mau-1.mp4', 'mau-2.mp4']
        hub.add_source = add_source
        r = c.post('/api/demo', data={'n': '2', **data}, headers=WRITE)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(r.json()['added']), 2)
        return calls

    def test_mac_dinh_khong_phat_lap(self):
        self.assertEqual(self.loop_passed(), [False, False])

    def test_khong_tich_phat_lap(self):
        self.assertEqual(self.loop_passed(loop='false'), [False, False])

    def test_tich_phat_lap(self):
        self.assertEqual(self.loop_passed(loop='true'), [True, True])


if __name__ == '__main__':
    unittest.main(verbosity=2)
