/*
 * compositesim-obs.c — OBS のフィルタ「コンポジット映像 (CompositeSim)」(PLAN §13)。
 *
 * 映像を映像チップの画素 (広い DAC: 横 768 ドット、各色 8 ビット) に縮め、本番のランタイム (compositesim_rt.dll) の鎖
 * (生成回路 → 伝送路 → 受像機) を回して、受像機の表示を描く。鎖は OBS の GPU とは別の GPU のデバイス (Vulkan) で回る。
 *
 * 1 フレームの流れ (描画のスレッド、video_tick ごとに 1 回):
 *   1. 元の映像を元の大きさで描く (full)。
 *   2. 画面の比の設定で 4:3 に合わせ、映像チップの画素の大きさに面積の平均で縮める (small。線形の光で平均)。
 *   3. small を読み戻し用の面に写す。ふつうは前のフレームの面を読む (OBS の GPU を止めない)。低遅延なら今のフレームを読む。
 *   4. 画素を鎖に渡す。ふつうは submit (表示は前のフレーム)、低遅延なら step (このフレームの表示、GPU の完了を待つ)。
 *      480i は OBS が 50 fps 以上なら 2 フレームを第 1・第 2 フィールド (偶数・奇数の行) にして 1 回渡す。
 *   5. 表示を OBS のテクスチャに写して描く。
 * 遅れは、ふつう 2 フレーム (読み戻し 1 + パイプライン 1)、低遅延 0 フレーム。
 *
 * 鎖の読み込み (シェーダを作る。数秒) は別のスレッドで行い、その間は元の映像をそのまま出す。
 * パラメータは csrt_chain_set_param で次のフレームから効く (伝送路の項目は、調整できる形で書き出したバンドルだけ)。
 * 設定は外から OSC (UDP) でも変えられる (下の「外部からの操作」)。
 */
#include <obs-module.h>
#include <graphics/vec4.h>
#include <util/dstr.h>
#include <util/platform.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compositesim_rt.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <windows.h>
typedef SRWLOCK cs_lock_t;
typedef HANDLE cs_thread_t;
#define CS_LOCK_INIT SRWLOCK_INIT
#define cs_lock_init(l) InitializeSRWLock(l)
#define cs_lock(l) AcquireSRWLockExclusive(l)
#define cs_unlock(l) ReleaseSRWLockExclusive(l)
#define cs_lock_free(l) ((void)(l))
typedef SOCKET cs_sock_t;
#define CS_BADSOCK INVALID_SOCKET
#define cs_closesocket closesocket
#define cs_sockerr() WSAGetLastError()
typedef volatile LONG cs_flag_t;
#define cs_flag_set(p) InterlockedExchange((p), 1)
#define cs_flag_get(p) InterlockedCompareExchange((p), 0, 0)
#else
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <pthread.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
typedef pthread_mutex_t cs_lock_t;
typedef pthread_t cs_thread_t;
#define CS_LOCK_INIT PTHREAD_MUTEX_INITIALIZER
#define cs_lock_init(l) pthread_mutex_init(l, NULL)
#define cs_lock(l) pthread_mutex_lock(l)
#define cs_unlock(l) pthread_mutex_unlock(l)
#define cs_lock_free(l) pthread_mutex_destroy(l)
typedef int cs_sock_t;
#define CS_BADSOCK (-1)
#define cs_closesocket close
#define cs_sockerr() errno
typedef volatile int cs_flag_t;
#define cs_flag_set(p) __atomic_store_n((p), 1, __ATOMIC_SEQ_CST)
#define cs_flag_get(p) __atomic_load_n((p), __ATOMIC_SEQ_CST)
#endif

OBS_DECLARE_MODULE()
OBS_MODULE_USE_DEFAULT_LOCALE("compositesim", "en-US")

#define T_(s) obs_module_text(s)
#define LOG(level, fmt, ...) blog(level, "[compositesim] " fmt, ##__VA_ARGS__)

/* ---- パラメータ (UI の値 × scale = 鎖の値。範囲は runtime の params.rs の DEFS の中) ---- */

enum { K_SLIDER, K_FLOAT, K_BOOL };
enum { G_PIC, G_RX, G_CH, G_COUNT };

struct pdef {
	const char *key;   /* 設定の名前 (UI の文字列は "P.<key>") */
	const char *param; /* 鎖のパラメータの名前 */
	int kind, group;
	double lo, hi, step, def, scale;
};

/* 既定は ReceiverConfig・ChannelConfig の既定 (プリセットのバンドルの値) と同じ */
static const struct pdef PD[] = {
	{"hue", "rx.hue_deg", K_SLIDER, G_PIC, -180, 180, 0.5, 0, 1},
	{"saturation", "rx.saturation", K_SLIDER, G_PIC, 0, 4, 0.01, 1, 1},
	{"contrast", "rx.contrast", K_SLIDER, G_PIC, 0, 4, 0.01, 1, 1},
	{"brightness", "rx.brightness", K_SLIDER, G_PIC, -100, 100, 0.5, 0, 1},
	{"h_hold", "rx.h_hold", K_SLIDER, G_RX, -10, 10, 0.01, 0, 0.01}, /* % */
	{"v_free", "rx.v_free", K_SLIDER, G_RX, 30, 120, 0.1, 55, 1},
	{"xtal_ppm", "rx.xtal_ppm", K_SLIDER, G_RX, -3000, 3000, 1, 0, 1},
	{"afc_fn", "rx.afc_fn", K_SLIDER, G_RX, 20, 1500, 1, 400, 1},
	{"afc_zeta", "rx.afc_zeta", K_SLIDER, G_RX, 0.1, 1.5, 0.01, 0.7, 1},
	{"apc_fn", "rx.apc_fn", K_SLIDER, G_RX, 10, 1000, 1, 200, 1},
	{"apc_zeta", "rx.apc_zeta", K_SLIDER, G_RX, 0.1, 2, 0.01, 0.8, 1},
	{"acc", "rx.acc", K_BOOL, G_RX, 0, 1, 1, 1, 1},
	{"killer", "rx.killer", K_BOOL, G_RX, 0, 1, 1, 1, 1},
	{"clamp", "rx.clamp", K_BOOL, G_RX, 0, 1, 1, 1, 1},
	{"noise", "ch.noise_rms", K_SLIDER, G_CH, 0, 200, 0.5, 0, 0.001}, /* mV */
	{"hum_v", "ch.hum_v", K_SLIDER, G_CH, 0, 300, 0.5, 0, 0.001},     /* mV */
	{"hum_freq", "ch.hum_freq", K_SLIDER, G_CH, 1, 1000, 0.1, 60, 1},
	{"crosstalk", "ch.crosstalk", K_SLIDER, G_CH, 0, 4, 0.01, 0, 1},
	{"length", "ch.length", K_SLIDER, G_CH, 0, 100, 0.1, 0, 1},
	{"r_source", "ch.r_source", K_FLOAT, G_CH, 1, 100000, 0.5, 75, 1},
	{"r_load", "ch.r_load", K_FLOAT, G_CH, 1, 100000, 0.5, 75, 1},
};
#define NP (sizeof PD / sizeof PD[0])

static const char *GROUP_KEY[G_COUNT] = {"G.Picture", "G.Receiver", "G.Channel"};

enum { ASPECT_STRETCH, ASPECT_CROP, ASPECT_FIT };

struct csf {
	obs_source_t *ctx;
	cs_lock_t lock;

	/* 設定 (UI のスレッドが書き、描画のスレッドが読む。lock) */
	double val[NP];
	bool val_dirty;
	int aspect;
	bool low_latency, gaps;
	char preset[256];

	/* 読み込み (lock)。want_gen を進めると読み込み中の結果は捨てる */
	char want[1024];
	unsigned want_gen;
	bool loader_running, loader_started;
	cs_thread_t loader;
	CsrtChain *loaded;
	bool load_ready;
	char load_err[512];

	/* 描画のスレッドだけ */
	CsrtChain *chain;
	uint32_t pw, ph, h2, w;
	bool interlaced;
	gs_texrender_t *full, *small;
	gs_stagesurf_t *stage[2];
	bool staged[2];
	int si;
	gs_texture_t *out;
	uint32_t out_h;
	bool out_gaps;
	uint32_t *pix;
	int field;
	bool have_out, processed, was_low;
	double applied[NP];
	bool applied_valid;
	unsigned frames, errors;

	/* OSC: 今の設定と状態 (cs_update・cs_tick・cs_destroy だけが書く。状態はプロパティの画面が読む)、
	 * 受け手と一覧のつなぎ (g_osc) */
	bool osc_on, osc_remote;
	int osc_port;
	volatile int osc_state;
	float osc_wait;
	struct osc_rx *osc_rx;
	struct csf *osc_next;
};

/* ---- 鎖の読み込み (別のスレッド) ---- */

static void *load_main(void *data)
{
	struct csf *f = data;
	for (;;) {
		char path[1024];
		cs_lock(&f->lock);
		unsigned gen = f->want_gen;
		snprintf(path, sizeof path, "%s", f->want);
		cs_unlock(&f->lock);

		char err[512] = "";
		CsrtChain *c = NULL;
		if (path[0]) {
			uint64_t t0 = os_gettime_ns();
			c = csrt_chain_new(path, "", err, sizeof err);
			if (c)
				LOG(LOG_INFO, "loaded %s (%.1f s)", path, (os_gettime_ns() - t0) * 1e-9);
			else
				LOG(LOG_WARNING, "failed to load %s: %s", path, err);
		}

		cs_lock(&f->lock);
		if (gen != f->want_gen) { /* 読み込みの間に変わった: 読み直す */
			cs_unlock(&f->lock);
			if (c)
				csrt_chain_free(c);
			continue;
		}
		if (f->loaded)
			csrt_chain_free(f->loaded);
		f->loaded = c;
		f->load_ready = true;
		snprintf(f->load_err, sizeof f->load_err, "%s", err);
		f->loader_running = false;
		cs_unlock(&f->lock);
		return NULL;
	}
}

#ifdef _WIN32
static DWORD WINAPI load_thread(LPVOID data)
{
	load_main(data);
	return 0;
}
#endif

static void loader_join(struct csf *f)
{
	if (!f->loader_started)
		return;
#ifdef _WIN32
	WaitForSingleObject(f->loader, INFINITE);
	CloseHandle(f->loader);
#else
	pthread_join(f->loader, NULL);
#endif
	f->loader_started = false;
}

/* 呼ぶ側が lock を持つ */
static void start_load_locked(struct csf *f, const char *path)
{
	snprintf(f->want, sizeof f->want, "%s", path);
	f->want_gen++;
	if (f->loader_running)
		return; /* 走っているスレッドが読み直す */
	loader_join(f); /* 前のスレッドは終わっている */
	f->loader_running = true;
#ifdef _WIN32
	f->loader = CreateThread(NULL, 0, load_thread, f, 0, NULL);
	f->loader_started = f->loader != NULL;
#else
	f->loader_started = pthread_create(&f->loader, NULL, load_main, f) == 0;
#endif
	if (!f->loader_started)
		f->loader_running = false;
}

static char *preset_path(const char *name)
{
	if (!name || !*name)
		return NULL;
	struct dstr d = {0};
	dstr_printf(&d, "bundles/%s", name);
	char *p = obs_module_file(d.array);
	dstr_free(&d);
	return p;
}

/* 調整 (PD の項目) を既定に戻す (UI のボタンと OSC の reset) */
static void reset_adjustments(obs_source_t *ctx)
{
	obs_data_t *s = obs_source_get_settings(ctx);
	for (size_t i = 0; i < NP; i++)
		obs_data_unset_user_value(s, PD[i].key);
	obs_source_update(ctx, s);
	obs_data_release(s);
}

/* ---- 外部からの操作 (OSC、UDP) ----
 *
 * 設定で OSC を受けるようにしたフィルタは、(ポート, 受ける口) ごとの受け手 (osc_rx、スレッド 1 つ) を共有する。
 * 受ける口は同じ PC (127.0.0.1) か、すべてのネットワークの口 (osc_remote)。
 * 宛先:
 *   /compositesim/<項目> 値           その受け手を使うすべてのフィルタ
 *   /compositesim/<名前>/<項目> 値    名前がフィルタの名前か、フィルタをかけたソースの名前と同じフィルタ
 *   末尾に /norm                      値 0〜1 を UI の範囲 (lo〜hi) に直す (真偽は 0.5 以上で真)
 * 項目は設定の名前 (PD の key、preset、aspect、low_latency、gaps) と reset (引数なしでよい。調整を既定に戻す)。
 * 値は最初の引数 (i・h・f・d・T・F・s)。束 (#bundle) は中を順に処理する (時刻は見ない)。パターン (* など) は使えない。
 * 受けた値はフィルタの設定に書く (obs_source_update。映像のソースは次の tick で cs_update が呼ばれ、設定は保存される)。
 * 受け手のスレッドは g_osc を持ったまま書く。フィルタの destroy は g_osc を取って一覧から外すので、書く間は消えない。
 * OSC の設定 (osc・osc_port・osc_remote) は OSC からは変えない (cs_update が g_osc を取る)。
 * ポートを開けなかった (ほかのプログラムが使っている) ときは、プロパティの画面に出し、video_tick が OSC_RETRY 秒ごとに
 * 開き直す (記録は最初の 1 回だけ)。状態が変わったらプロパティの画面を作り直させる (obs_source_update_properties)。
 */

#define OSC_PREFIX "/compositesim/"
#define OSC_RETRY 2.0f

enum { OSC_OFF, OSC_LISTEN, OSC_FAIL };

struct osc_rx {
	struct osc_rx *next;
	int port;
	bool remote;
	int users; /* 使っているフィルタの数 (g_osc) */
	cs_sock_t sock;
	cs_thread_t th;
	cs_flag_t stop;
};

static cs_lock_t g_osc = CS_LOCK_INIT;
static struct osc_rx *g_osc_rx; /* 受け手の一覧 (g_osc) */
static struct csf *g_osc_head;  /* OSC を受けるフィルタの一覧 (g_osc) */
static int g_osc_warned;        /* 分からない宛先を記録した数 (g_osc) */
#ifdef _WIN32
static bool g_wsa;
#endif

static uint32_t be32(const uint8_t *p)
{
	return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3];
}

static uint64_t be64(const uint8_t *p)
{
	return (uint64_t)be32(p) << 32 | be32(p + 4);
}

/* OSC の文字列 (0 で終わり、4 バイトにそろえる)。p + *o から読んで *o を進める。壊れていれば NULL */
static const char *osc_string(const uint8_t *p, size_t n, size_t *o)
{
	size_t i = *o, j = i;
	while (j < n && p[j])
		j++;
	if (j >= n)
		return NULL;
	*o = (j + 4) & ~(size_t)3;
	return *o <= n ? (const char *)p + i : NULL;
}

struct osc_val {
	bool has, is_str;
	double num;
	const char *str;
};

/* 型の並び (",f" など) と最初の引数。o は型の並びの位置 */
static struct osc_val osc_first_arg(const uint8_t *p, size_t n, size_t o)
{
	struct osc_val v = {0};
	const char *tags = o < n ? osc_string(p, n, &o) : NULL;
	if (!tags || tags[0] != ',')
		return v;
	uint32_t u;
	uint64_t w;
	float fv;
	double dv;
	switch (tags[1]) {
	case 'i':
		if ((v.has = o + 4 <= n))
			v.num = (int32_t)be32(p + o);
		break;
	case 'h':
		if ((v.has = o + 8 <= n))
			v.num = (double)(int64_t)be64(p + o);
		break;
	case 'f':
		if ((v.has = o + 4 <= n)) {
			u = be32(p + o);
			memcpy(&fv, &u, 4);
			v.num = fv;
		}
		break;
	case 'd':
		if ((v.has = o + 8 <= n)) {
			w = be64(p + o);
			memcpy(&dv, &w, 8);
			v.num = dv;
		}
		break;
	case 'T':
		v.has = true;
		v.num = 1;
		break;
	case 'F':
		v.has = true;
		v.num = 0;
		break;
	case 's':
	case 'S':
		if ((v.str = osc_string(p, n, &o)) != NULL) {
			v.has = v.is_str = true;
			v.num = !strcmp(v.str, "true") ? 1.0 : atof(v.str);
		}
		break;
	}
	if (v.has && !isfinite(v.num))
		v.has = false;
	return v;
}

static const struct pdef *find_pd(const char *key)
{
	for (size_t i = 0; i < NP; i++)
		if (!strcmp(PD[i].key, key))
			return &PD[i];
	return NULL;
}

static void osc_unknown(const char *addr, const char *why)
{
	if (g_osc_warned < 20) {
		g_osc_warned++;
		LOG(LOG_INFO, "OSC: ignored %s (%s)", addr, why);
	}
}

static bool osc_name_match(struct csf *f, const char *name)
{
	const char *fn = obs_source_get_name(f->ctx);
	if (fn && !strcmp(fn, name))
		return true;
	obs_source_t *par = obs_filter_get_parent(f->ctx);
	const char *pn = par ? obs_source_get_name(par) : NULL;
	return pn && !strcmp(pn, name);
}

static double clamp(double x, double lo, double hi)
{
	return x < lo ? lo : x > hi ? hi : x;
}

/* 1 つのメッセージ (g_osc を持って呼ぶ) */
static void osc_message(struct osc_rx *rx, const char *addr, struct osc_val v)
{
	const size_t np = strlen(OSC_PREFIX);
	if (strncmp(addr, OSC_PREFIX, np) != 0)
		return;
	char buf[512];
	snprintf(buf, sizeof buf, "%s", addr + np);
	char *seg[4];
	int ns = 0;
	for (char *s = buf;;) {
		if (ns == 4) {
			osc_unknown(addr, "too many parts");
			return;
		}
		seg[ns++] = s;
		char *sl = strchr(s, '/');
		if (!sl)
			break;
		*sl = 0;
		s = sl + 1;
	}
	const bool norm = ns >= 2 && !strcmp(seg[ns - 1], "norm");
	if (norm)
		ns--;
	if (ns > 2 || !seg[ns - 1][0] || (ns == 2 && !seg[0][0])) {
		osc_unknown(addr, "address");
		return;
	}
	const char *name = ns == 2 ? seg[0] : NULL, *key = seg[ns - 1];

	obs_data_t *d = NULL;
	const bool reset = !strcmp(key, "reset");
	const struct pdef *pd = find_pd(key);
	if (!reset && !v.has) {
		osc_unknown(addr, "no value");
		return;
	}
	if (reset) {
		d = NULL; /* 値は見ない */
	} else if (pd) {
		d = obs_data_create();
		if (pd->kind == K_BOOL)
			obs_data_set_bool(d, key, norm ? v.num >= 0.5 : v.num != 0);
		else
			obs_data_set_double(d, key, clamp(norm ? pd->lo + clamp(v.num, 0, 1) * (pd->hi - pd->lo) : v.num, pd->lo, pd->hi));
	} else if (!strcmp(key, "preset") && v.is_str) {
		d = obs_data_create();
		obs_data_set_string(d, key, v.str);
	} else if (!strcmp(key, "aspect")) {
		d = obs_data_create();
		obs_data_set_int(d, key, (long long)clamp(floor((norm ? 2 * v.num : v.num) + 0.5), ASPECT_STRETCH, ASPECT_FIT));
	} else if (!strcmp(key, "low_latency") || !strcmp(key, "gaps")) {
		d = obs_data_create();
		obs_data_set_bool(d, key, norm ? v.num >= 0.5 : v.num != 0);
	} else {
		osc_unknown(addr, "unknown setting");
		return;
	}
	for (struct csf *f = g_osc_head; f; f = f->osc_next) {
		if (f->osc_rx != rx || (name && !osc_name_match(f, name)))
			continue;
		if (reset)
			reset_adjustments(f->ctx);
		else
			obs_source_update(f->ctx, d);
	}
	obs_data_release(d);
}

/* 1 つのパケット (メッセージか束。g_osc を持って呼ぶ) */
static void osc_packet(struct osc_rx *rx, const uint8_t *p, size_t n, int depth)
{
	if (n >= 16 && !memcmp(p, "#bundle", 8)) {
		if (depth >= 4)
			return;
		for (size_t o = 16; o + 4 <= n;) {
			const size_t len = be32(p + o);
			o += 4;
			if (len > n - o || len % 4)
				return;
			osc_packet(rx, p + o, len, depth + 1);
			o += len;
		}
		return;
	}
	size_t o = 0;
	const char *addr = osc_string(p, n, &o);
	if (addr && addr[0] == '/')
		osc_message(rx, addr, osc_first_arg(p, n, o));
}

static void *osc_main(void *data)
{
	struct osc_rx *rx = data;
	uint8_t *buf = bmalloc(65536);
	while (!cs_flag_get(&rx->stop)) {
		fd_set rd;
		FD_ZERO(&rd);
		FD_SET(rx->sock, &rd);
		struct timeval tv = {0, 50000}; /* 止めるときに待つ長さの上限 */
		const int r = select((int)rx->sock + 1, &rd, NULL, NULL, &tv);
		if (r < 0)
			os_sleep_ms(50);
		if (r <= 0)
			continue;
		const int n = recv(rx->sock, (char *)buf, 65536, 0);
		if (n <= 0)
			continue; /* Windows は ICMP の到達不能でも失敗を返す */
		cs_lock(&g_osc);
		osc_packet(rx, buf, (size_t)n, 0);
		cs_unlock(&g_osc);
	}
	bfree(buf);
	return NULL;
}

#ifdef _WIN32
static DWORD WINAPI osc_thread(LPVOID data)
{
	osc_main(data);
	return 0;
}
#endif

static const char *osc_host(bool remote)
{
	return remote ? "0.0.0.0" : "127.0.0.1";
}

/* quiet: 開けなくても記録しない (やり直し) */
static struct osc_rx *osc_open(int port, bool remote, bool quiet)
{
	cs_sock_t s = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
	if (s == CS_BADSOCK) {
		if (!quiet)
			LOG(LOG_WARNING, "OSC: socket failed (%d)", cs_sockerr());
		return NULL;
	}
	struct sockaddr_in a;
	memset(&a, 0, sizeof a);
	a.sin_family = AF_INET;
	a.sin_port = htons((unsigned short)port);
	a.sin_addr.s_addr = htonl(remote ? INADDR_ANY : INADDR_LOOPBACK);
	if (bind(s, (struct sockaddr *)&a, sizeof a) != 0) {
		if (!quiet)
			LOG(LOG_WARNING, "OSC: cannot listen on %s:%d (error %d; another program may use the port)",
			    osc_host(remote), port, cs_sockerr());
		cs_closesocket(s);
		return NULL;
	}
	struct osc_rx *rx = bzalloc(sizeof *rx);
	rx->port = port;
	rx->remote = remote;
	rx->sock = s;
#ifdef _WIN32
	rx->th = CreateThread(NULL, 0, osc_thread, rx, 0, NULL);
	const bool ok = rx->th != NULL;
#else
	const bool ok = pthread_create(&rx->th, NULL, osc_main, rx) == 0;
#endif
	if (!ok) {
		LOG(LOG_WARNING, "OSC: thread failed");
		cs_closesocket(s);
		bfree(rx);
		return NULL;
	}
	LOG(LOG_INFO, "OSC: listening on %s:%d", osc_host(remote), port);
	return rx;
}

/* 受け手を止めて捨てる (g_osc を持たずに呼ぶ。一覧からは外してある) */
static void osc_close(struct osc_rx *rx)
{
	cs_flag_set(&rx->stop);
#ifdef _WIN32
	WaitForSingleObject(rx->th, INFINITE);
	CloseHandle(rx->th);
#else
	pthread_join(rx->th, NULL);
#endif
	cs_closesocket(rx->sock);
	LOG(LOG_INFO, "OSC: stopped %s:%d", osc_host(rx->remote), rx->port);
	bfree(rx);
}

/* 今の受け手から外す (使う人がいなくなれば止める。g_osc を持たずに呼ぶ) */
static void osc_detach(struct csf *f)
{
	struct osc_rx *drop = NULL;
	cs_lock(&g_osc);
	if (f->osc_rx) {
		for (struct csf **pp = &g_osc_head; *pp; pp = &(*pp)->osc_next)
			if (*pp == f) {
				*pp = f->osc_next;
				break;
			}
		if (--f->osc_rx->users == 0) {
			for (struct osc_rx **pp = &g_osc_rx; *pp; pp = &(*pp)->next)
				if (*pp == f->osc_rx) {
					*pp = f->osc_rx->next;
					break;
				}
			drop = f->osc_rx;
		}
		f->osc_rx = NULL;
		f->osc_next = NULL;
	}
	cs_unlock(&g_osc);
	if (drop)
		osc_close(drop);
}

/* f の設定の (ポート, 口) の受け手を使うか、開く (g_osc を持たずに呼ぶ) */
static void osc_attach(struct csf *f, bool quiet)
{
	cs_lock(&g_osc);
	struct osc_rx *rx = g_osc_rx;
	while (rx && (rx->port != f->osc_port || rx->remote != f->osc_remote))
		rx = rx->next;
	if (!rx && (rx = osc_open(f->osc_port, f->osc_remote, quiet)) != NULL) {
		rx->next = g_osc_rx;
		g_osc_rx = rx;
	}
	if (rx) {
		rx->users++;
		f->osc_rx = rx;
		f->osc_next = g_osc_head;
		g_osc_head = f;
	}
	cs_unlock(&g_osc);
}

static void osc_set_state(struct csf *f, int state)
{
	f->osc_wait = 0;
	if (f->osc_state == state)
		return;
	f->osc_state = state;
	obs_source_update_properties(f->ctx); /* 開いているプロパティの画面に状態を出す */
}

/* フィルタの OSC の設定を合わせる (cs_update。g_osc を持たずに呼ぶ) */
static void osc_sync(struct csf *f, bool on, int port, bool remote)
{
	if (on == f->osc_on && (!on || (port == f->osc_port && remote == f->osc_remote)))
		return;
	f->osc_on = on;
	f->osc_port = port;
	f->osc_remote = remote;
	osc_detach(f); /* 同じポートで開き直す前に閉じる */
	if (on)
		osc_attach(f, false);
	osc_set_state(f, !on ? OSC_OFF : f->osc_rx ? OSC_LISTEN : OSC_FAIL);
}

/* 開けなかったポートを OSC_RETRY 秒ごとに開き直す (cs_tick) */
static void osc_retry(struct csf *f, float seconds)
{
	if (f->osc_state != OSC_FAIL || (f->osc_wait += seconds) < OSC_RETRY)
		return;
	f->osc_wait = 0;
	osc_attach(f, true);
	if (f->osc_rx)
		osc_set_state(f, OSC_LISTEN);
}

/* ---- 設定 ---- */

static const char *cs_name(void *unused)
{
	UNUSED_PARAMETER(unused);
	return T_("Name");
}

static void cs_defaults(obs_data_t *s)
{
	obs_data_set_default_string(s, "preset", "240p");
	obs_data_set_default_int(s, "aspect", ASPECT_STRETCH);
	obs_data_set_default_bool(s, "low_latency", false);
	obs_data_set_default_bool(s, "gaps", false);
	obs_data_set_default_bool(s, "osc", false);
	obs_data_set_default_int(s, "osc_port", 9000);
	obs_data_set_default_bool(s, "osc_remote", false);
	for (size_t i = 0; i < NP; i++) {
		if (PD[i].kind == K_BOOL)
			obs_data_set_default_bool(s, PD[i].key, PD[i].def != 0);
		else
			obs_data_set_default_double(s, PD[i].key, PD[i].def / PD[i].scale);
	}
}

static void cs_update(void *data, obs_data_t *s)
{
	struct csf *f = data;
	double v[NP];
	for (size_t i = 0; i < NP; i++)
		v[i] = PD[i].kind == K_BOOL ? (obs_data_get_bool(s, PD[i].key) ? 1.0 : 0.0)
					    : obs_data_get_double(s, PD[i].key) * PD[i].scale;
	const char *preset = obs_data_get_string(s, "preset");

	cs_lock(&f->lock);
	memcpy(f->val, v, sizeof v);
	f->val_dirty = true;
	f->aspect = (int)obs_data_get_int(s, "aspect");
	f->low_latency = obs_data_get_bool(s, "low_latency");
	f->gaps = obs_data_get_bool(s, "gaps");
	if (strcmp(preset, f->preset) != 0) {
		snprintf(f->preset, sizeof f->preset, "%s", preset);
		char *path = preset_path(preset);
		start_load_locked(f, path ? path : "");
		bfree(path);
	}
	cs_unlock(&f->lock);

	osc_sync(f, obs_data_get_bool(s, "osc"), (int)obs_data_get_int(s, "osc_port"), obs_data_get_bool(s, "osc_remote"));
}

static bool reset_clicked(obs_properties_t *props, obs_property_t *p, void *data)
{
	struct csf *f = data;
	if (!f)
		return false;
	reset_adjustments(f->ctx);
	UNUSED_PARAMETER(props);
	UNUSED_PARAMETER(p);
	return true;
}

static void add_presets(obs_property_t *list)
{
	char *dir = obs_module_file("bundles");
	os_dir_t *d = dir ? os_opendir(dir) : NULL;
	if (d) {
		struct os_dirent *e;
		while ((e = os_readdir(d)) != NULL) {
			if (!e->directory || e->d_name[0] == '.')
				continue;
			struct dstr key = {0};
			dstr_printf(&key, "Preset.%s", e->d_name);
			const char *label = NULL;
			if (!obs_module_get_string(key.array, &label))
				label = e->d_name;
			obs_property_list_add_string(list, label, e->d_name);
			dstr_free(&key);
		}
		os_closedir(d);
	}
	bfree(dir);
}

static obs_properties_t *cs_properties(void *data)
{
	obs_properties_t *p = obs_properties_create();

	obs_property_t *list =
		obs_properties_add_list(p, "preset", T_("Preset"), OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
	add_presets(list);
	obs_property_set_long_description(list, T_("Preset.Description"));

	obs_property_t *asp =
		obs_properties_add_list(p, "aspect", T_("Aspect"), OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(asp, T_("Aspect.Stretch"), ASPECT_STRETCH);
	obs_property_list_add_int(asp, T_("Aspect.Crop"), ASPECT_CROP);
	obs_property_list_add_int(asp, T_("Aspect.Fit"), ASPECT_FIT);

	obs_property_t *ll = obs_properties_add_bool(p, "low_latency", T_("LowLatency"));
	obs_property_set_long_description(ll, T_("LowLatency.Description"));
	obs_property_t *gp = obs_properties_add_bool(p, "gaps", T_("Gaps"));
	obs_property_set_long_description(gp, T_("Gaps.Description"));

	obs_properties_t *g[G_COUNT];
	for (int i = 0; i < G_COUNT; i++)
		g[i] = obs_properties_create();
	for (size_t i = 0; i < NP; i++) {
		struct dstr key = {0};
		dstr_printf(&key, "P.%s", PD[i].key);
		const char *label = T_(key.array);
		obs_properties_t *gi = g[PD[i].group];
		if (PD[i].kind == K_BOOL)
			obs_properties_add_bool(gi, PD[i].key, label);
		else if (PD[i].kind == K_SLIDER)
			obs_properties_add_float_slider(gi, PD[i].key, label, PD[i].lo, PD[i].hi, PD[i].step);
		else
			obs_properties_add_float(gi, PD[i].key, label, PD[i].lo, PD[i].hi, PD[i].step);
		dstr_free(&key);
	}
	for (int i = 0; i < G_COUNT; i++) {
		obs_property_t *gr = obs_properties_add_group(p, GROUP_KEY[i], T_(GROUP_KEY[i]), OBS_GROUP_NORMAL, g[i]);
		if (i == G_CH)
			obs_property_set_long_description(gr, T_("G.Channel.Description"));
	}
	obs_properties_add_button2(p, "reset", T_("Reset"), reset_clicked, data);

	/* 外部からの操作 (見出しのチェックが設定の osc) */
	obs_properties_t *go = obs_properties_create();
	obs_properties_add_int(go, "osc_port", T_("Osc.Port"), 1024, 65535, 1);
	obs_property_t *rm = obs_properties_add_bool(go, "osc_remote", T_("Osc.Remote"));
	obs_property_set_long_description(rm, T_("Osc.Remote.Description"));
	const struct csf *f = data;
	if (f && f->osc_on) { /* 状態 (変わると osc_set_state が画面を作り直させる) */
		const bool ok = f->osc_state == OSC_LISTEN;
		obs_property_t *st =
			obs_properties_add_text(go, "osc_status", T_(ok ? "Osc.Listening" : "Osc.Failed"), OBS_TEXT_INFO);
		if (!ok)
			obs_property_text_set_info_type(st, OBS_TEXT_INFO_WARNING);
	}
	obs_properties_add_text(go, "osc_help", T_("Osc.Help"), OBS_TEXT_INFO);
	obs_properties_add_group(p, "osc", T_("Osc"), OBS_GROUP_CHECKABLE, go);
	return p;
}

/* ---- 作る・捨てる ---- */

static void free_gs(struct csf *f)
{
	gs_texrender_destroy(f->full);
	gs_texrender_destroy(f->small);
	gs_stagesurface_destroy(f->stage[0]);
	gs_stagesurface_destroy(f->stage[1]);
	gs_texture_destroy(f->out);
	f->full = f->small = NULL;
	f->stage[0] = f->stage[1] = NULL;
	f->out = NULL;
}

static void *cs_create(obs_data_t *settings, obs_source_t *source)
{
	struct csf *f = bzalloc(sizeof *f);
	f->ctx = source;
	cs_lock_init(&f->lock);
	f->preset[0] = 1; /* 最初の update で必ず読み込む */
	f->preset[1] = 0;
	cs_update(f, settings);
	return f;
}

static void cs_destroy(void *data)
{
	struct csf *f = data;
	osc_detach(f); /* 受け手が f に書かなくなる (プロパティの画面は作り直させない) */
	cs_lock(&f->lock);
	f->want_gen++; /* 読み込み中の結果は捨てる */
	f->want[0] = 0;
	cs_unlock(&f->lock);
	loader_join(f);
	if (f->loaded)
		csrt_chain_free(f->loaded);
	if (f->chain)
		csrt_chain_free(f->chain);
	obs_enter_graphics();
	free_gs(f);
	obs_leave_graphics();
	bfree(f->pix);
	cs_lock_free(&f->lock);
	bfree(f);
}

/* 読み込み終えた鎖に入れ替える (描画のスレッド) */
static void take_loaded(struct csf *f)
{
	cs_lock(&f->lock);
	if (!f->load_ready) {
		cs_unlock(&f->lock);
		return;
	}
	CsrtChain *c = f->loaded;
	f->loaded = NULL;
	f->load_ready = false;
	cs_unlock(&f->lock);

	if (f->chain)
		csrt_chain_free(f->chain);
	f->chain = NULL;
	free_gs(f);
	f->have_out = false;
	f->applied_valid = false;
	f->staged[0] = f->staged[1] = false;
	f->field = 0;
	f->was_low = false;
	f->frames = f->errors = 0;
	if (!c)
		return;
	uint32_t sz[4], ps[3];
	csrt_chain_size(c, sz);
	if (sz[3] != 0 || csrt_chain_pixel_size(c, ps) != 0 || ps[2] == 0) {
		LOG(LOG_WARNING, "the bundle is not a generator chain with an RGB DAC");
		csrt_chain_free(c);
		return;
	}
	f->chain = c;
	f->h2 = sz[1];
	f->w = sz[2];
	f->pw = ps[0];
	f->ph = ps[1];
	f->interlaced = f->ph == f->h2; /* 480i: 映像チップの行 = 表示の行 (偶数の行が第 1 フィールド) */
	bfree(f->pix);
	f->pix = bzalloc((size_t)f->pw * f->ph * 4);
	f->full = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
	f->small = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
	f->stage[0] = gs_stagesurface_create(f->pw, f->ph, GS_RGBA);
	f->stage[1] = gs_stagesurface_create(f->pw, f->ph, GS_RGBA);
	LOG(LOG_INFO, "chain: pixels %ux%u (%u bit), display %ux%u, %s", f->pw, f->ph, ps[2], f->w, f->h2,
	    f->interlaced ? "480i" : "240p");
}

/* ---- 描画 ---- */

static void out_size(struct csf *f, uint32_t cx, uint32_t cy, uint32_t *ow, uint32_t *oh)
{
	int aspect;
	cs_lock(&f->lock);
	aspect = f->aspect;
	cs_unlock(&f->lock);
	*ow = cx;
	*oh = cy;
	if (aspect != ASPECT_STRETCH && cy)
		*ow = (cy * 4 + 1) / 3; /* 4:3 */
}

static uint32_t cs_width(void *data)
{
	struct csf *f = data;
	obs_source_t *t = obs_filter_get_target(f->ctx);
	uint32_t ow, oh;
	out_size(f, t ? obs_source_get_base_width(t) : 0, t ? obs_source_get_base_height(t) : 0, &ow, &oh);
	return ow;
}

static uint32_t cs_height(void *data)
{
	struct csf *f = data;
	obs_source_t *t = obs_filter_get_target(f->ctx);
	return t ? obs_source_get_base_height(t) : 0;
}

static void cs_tick(void *data, float seconds)
{
	struct csf *f = data;
	f->processed = false;
	osc_retry(f, seconds);
}

static enum gs_color_space cs_color_space(void *data, size_t count, const enum gs_color_space *preferred)
{
	UNUSED_PARAMETER(data);
	UNUSED_PARAMETER(count);
	UNUSED_PARAMETER(preferred);
	return GS_CS_SRGB;
}

static void apply_params(struct csf *f)
{
	double v[NP];
	bool dirty;
	cs_lock(&f->lock);
	dirty = f->val_dirty || !f->applied_valid;
	memcpy(v, f->val, sizeof v);
	f->val_dirty = false;
	cs_unlock(&f->lock);
	if (!dirty)
		return;
	for (size_t i = 0; i < NP; i++) {
		if (f->applied_valid && v[i] == f->applied[i])
			continue;
		char err[256];
		double x = v[i];
		if (x < PD[i].lo * PD[i].scale)
			x = PD[i].lo * PD[i].scale;
		if (x > PD[i].hi * PD[i].scale)
			x = PD[i].hi * PD[i].scale;
		if (csrt_chain_set_param(f->chain, PD[i].param, x, err, sizeof err) != 0)
			LOG(LOG_WARNING, "%s", err);
		f->applied[i] = v[i];
	}
	f->applied_valid = true;
}

/* 1. 元の映像を元の大きさで full に描く (gpu-delay と同じ形) */
static bool render_full(struct csf *f, obs_source_t *target, obs_source_t *parent, uint32_t cx, uint32_t cy)
{
	gs_texrender_reset(f->full);
	gs_blend_state_push();
	gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
	bool ok = gs_texrender_begin_with_color_space(f->full, cx, cy, GS_CS_SRGB);
	if (ok) {
		uint32_t flags = obs_source_get_output_flags(target);
		bool custom_draw = (flags & OBS_SOURCE_CUSTOM_DRAW) != 0;
		bool async = (flags & OBS_SOURCE_ASYNC) != 0;
		struct vec4 clear;
		vec4_zero(&clear);
		gs_clear(GS_CLEAR_COLOR, &clear, 0.0f, 0);
		gs_ortho(0.0f, (float)cx, 0.0f, (float)cy, -100.0f, 100.0f);
		if (target == parent && !custom_draw && !async)
			obs_source_default_render(target);
		else
			obs_source_video_render(target);
		gs_texrender_end(f->full);
	}
	gs_blend_state_pop();
	return ok;
}

/* 2. 4:3 に合わせて映像チップの画素の大きさに縮める (面積の平均、線形の光で。透明な所は黒の上に重ねる) */
static bool render_small(struct csf *f, uint32_t cx, uint32_t cy, int aspect)
{
	gs_texture_t *tex = gs_texrender_get_texture(f->full);
	if (!tex)
		return false;
	gs_texrender_reset(f->small);
	if (!gs_texrender_begin_with_color_space(f->small, f->pw, f->ph, GS_CS_SRGB))
		return false;
	struct vec4 black;
	vec4_set(&black, 0.0f, 0.0f, 0.0f, 1.0f);
	gs_clear(GS_CLEAR_COLOR, &black, 0.0f, 0);

	/* 元の映像の使う範囲 (sx, sy, sw, sh) と、描く面 (vw × vh、元の映像の画素の単位) の中の位置 (ox, oy) */
	uint32_t sx = 0, sy = 0, sw = cx, sh = cy;
	float vw = (float)cx, vh = (float)cy, ox = 0.0f, oy = 0.0f;
	const bool wide = (uint64_t)cx * 3 > (uint64_t)cy * 4;
	if (aspect == ASPECT_CROP) {
		if (wide) {
			sw = (cy * 4 + 1) / 3;
			sx = (cx - sw) / 2;
		} else {
			sh = (cx * 3 + 2) / 4;
			sy = (cy - sh) / 2;
		}
		vw = (float)sw;
		vh = (float)sh;
	} else if (aspect == ASPECT_FIT) {
		if (wide) {
			vh = (float)cx * 3.0f / 4.0f;
			oy = (vh - (float)cy) * 0.5f;
		} else {
			vw = (float)cy * 4.0f / 3.0f;
			ox = (vw - (float)cx) * 0.5f;
		}
	}

	gs_effect_t *e = obs_get_base_effect(OBS_EFFECT_AREA);
	struct vec2 bd, bdi;
	vec2_set(&bd, (float)cx, (float)cy);
	vec2_set(&bdi, 1.0f / (float)cx, 1.0f / (float)cy);
	gs_effect_set_vec2(gs_effect_get_param_by_name(e, "base_dimension"), &bd);
	gs_effect_set_vec2(gs_effect_get_param_by_name(e, "base_dimension_i"), &bdi);
	/* 元の映像の使う範囲が描かれる大きさ (画素) が元より大きければ拡大 */
	const float dw = (float)f->pw * (float)sw / vw, dh = (float)f->ph * (float)sh / vh;
	const char *tech = (dw > (float)sw || dh > (float)sh) ? "DrawUpscale" : "Draw";

	const bool prev = gs_framebuffer_srgb_enabled();
	gs_enable_framebuffer_srgb(true);
	gs_effect_set_texture_srgb(gs_effect_get_param_by_name(e, "image"), tex);
	gs_blend_state_push();
	gs_blend_function(GS_BLEND_SRCALPHA, GS_BLEND_INVSRCALPHA);
	gs_ortho(0.0f, vw, 0.0f, vh, -100.0f, 100.0f);
	gs_matrix_push();
	gs_matrix_identity();
	gs_matrix_translate3f(ox, oy, 0.0f);
	while (gs_effect_loop(e, tech)) {
		if (aspect == ASPECT_CROP)
			gs_draw_sprite_subregion(tex, 0, sx, sy, sw, sh);
		else
			gs_draw_sprite(tex, 0, cx, cy);
	}
	gs_matrix_pop();
	gs_blend_state_pop();
	gs_enable_framebuffer_srgb(prev);
	gs_texrender_end(f->small);
	return true;
}

static void chain_error(struct csf *f, const char *what, const char *err)
{
	if (f->errors++ < 8)
		LOG(LOG_WARNING, "%s: %s", what, err);
}

/* 4・5. 画素を鎖に渡し、表示を写す */
static void feed(struct csf *f, const uint8_t *data, uint32_t linesize, bool low)
{
	char err[512];
	bool frame_ready = false;
	struct obs_video_info ovi;
	double fps = obs_get_video_info(&ovi) && ovi.fps_den ? (double)ovi.fps_num / ovi.fps_den : 60.0;

	if (!f->interlaced || fps < 50.0) {
		/* 240p、または 480i で OBS のフレームが少ないとき: 1 フレームを両方のフィールドに */
		if (csrt_chain_set_pixels(f->chain, data, (size_t)linesize * f->ph, CSRT_PIX_RGBA8, f->pw, f->ph,
					  linesize, err, sizeof err) != 0) {
			chain_error(f, "set_pixels", err);
			return;
		}
		frame_ready = true;
		f->field = 0;
	} else {
		/* 480i: 2 フレームを第 1 フィールド (偶数の行)・第 2 フィールド (奇数の行) に */
		for (uint32_t y = (uint32_t)f->field; y < f->ph; y += 2)
			memcpy(f->pix + (size_t)y * f->pw, data + (size_t)y * linesize, (size_t)f->pw * 4);
		if (f->field == 1) {
			if (csrt_chain_set_pixels(f->chain, f->pix, (size_t)f->pw * f->ph * 4, CSRT_PIX_RGBA8, f->pw,
						  f->ph, (size_t)f->pw * 4, err, sizeof err) != 0) {
				chain_error(f, "set_pixels", err);
				return;
			}
			frame_ready = true;
		}
		f->field ^= 1;
	}
	if (!frame_ready)
		return;

	int r;
	if (low) {
		if (!f->was_low && f->frames && csrt_chain_flush(f->chain, err, sizeof err) != 0)
			chain_error(f, "flush", err);
		r = csrt_chain_step(f->chain, NULL, 0, err, sizeof err);
	} else {
		r = csrt_chain_submit(f->chain, NULL, 0, err, sizeof err);
	}
	f->was_low = low;
	if (r != 0) {
		chain_error(f, low ? "step" : "submit", err);
		return;
	}
	f->frames++;

	const uint32_t *pix = NULL;
	if (csrt_chain_map_rgba(f->chain, &pix, err, sizeof err) != 0) {
		if (f->frames > 2) /* 最初の submit の後はまだ表示がない */
			chain_error(f, "map_rgba", err);
		return;
	}
	bool gaps;
	cs_lock(&f->lock);
	gaps = f->gaps;
	cs_unlock(&f->lock);
	/* 240p は表示のフィールドの行だけ (隙間を見せるなら 2H 行のまま。行の間は黒) */
	const bool all_rows = f->interlaced || gaps;
	const uint32_t rows = all_rows ? f->h2 : f->h2 / 2;
	if (!f->out || f->out_h != rows) {
		gs_texture_destroy(f->out);
		f->out = gs_texture_create(f->w, rows, GS_RGBA, 1, NULL, GS_DYNAMIC);
		f->out_h = rows;
	}
	if (f->out) {
		gs_texture_set_image(f->out, (const uint8_t *)pix, f->w * 4 * (all_rows ? 1 : 2), false);
		f->have_out = true;
	}
}

static void process(struct csf *f, obs_source_t *target, obs_source_t *parent, uint32_t cx, uint32_t cy)
{
	int aspect;
	bool low;
	cs_lock(&f->lock);
	aspect = f->aspect;
	low = f->low_latency;
	cs_unlock(&f->lock);

	apply_params(f);
	if (!render_full(f, target, parent, cx, cy) || !render_small(f, cx, cy, aspect))
		return;

	/* 3. 読み戻し: ふつうは前のフレームの面 (OBS の GPU を待たない)、低遅延は今のフレームの面 */
	const int cur = f->si;
	f->si ^= 1;
	gs_stage_texture(f->stage[cur], gs_texrender_get_texture(f->small));
	f->staged[cur] = true;
	const int rd = low ? cur : cur ^ 1;
	if (!f->staged[rd])
		return;
	uint8_t *data;
	uint32_t linesize;
	if (!gs_stagesurface_map(f->stage[rd], &data, &linesize))
		return;
	feed(f, data, linesize, low);
	gs_stagesurface_unmap(f->stage[rd]);
}

static void draw_out(struct csf *f, uint32_t ow, uint32_t oh)
{
	const enum gs_color_space space = gs_get_color_space();
	const char *tech = "Draw";
	float multiplier = 1.0f;
	if (space == GS_CS_709_SCRGB) {
		tech = "DrawMultiply";
		multiplier = obs_get_video_sdr_white_level() / 80.0f;
	}
	gs_effect_t *e = obs_get_base_effect(OBS_EFFECT_OPAQUE);
	const bool prev = gs_framebuffer_srgb_enabled();
	gs_enable_framebuffer_srgb(true);
	gs_effect_set_texture_srgb(gs_effect_get_param_by_name(e, "image"), f->out);
	gs_effect_set_float(gs_effect_get_param_by_name(e, "multiplier"), multiplier);
	while (gs_effect_loop(e, tech))
		gs_draw_sprite(f->out, 0, ow, oh);
	gs_enable_framebuffer_srgb(prev);
}

static void cs_render(void *data, gs_effect_t *effect)
{
	struct csf *f = data;
	UNUSED_PARAMETER(effect);
	take_loaded(f);
	obs_source_t *target = obs_filter_get_target(f->ctx);
	obs_source_t *parent = obs_filter_get_parent(f->ctx);
	const uint32_t cx = target ? obs_source_get_base_width(target) : 0;
	const uint32_t cy = target ? obs_source_get_base_height(target) : 0;
	if (!f->chain || !target || !parent || !cx || !cy) {
		obs_source_skip_video_filter(f->ctx);
		return;
	}
	if (!f->processed) {
		f->processed = true;
		process(f, target, parent, cx, cy);
	}
	if (!f->have_out) {
		obs_source_skip_video_filter(f->ctx);
		return;
	}
	uint32_t ow, oh;
	out_size(f, cx, cy, &ow, &oh);
	draw_out(f, ow, oh);
}

static struct obs_source_info cs_filter = {
	.id = "compositesim_filter",
	.type = OBS_SOURCE_TYPE_FILTER,
	.output_flags = OBS_SOURCE_VIDEO,
	.get_name = cs_name,
	.create = cs_create,
	.destroy = cs_destroy,
	.update = cs_update,
	.get_defaults = cs_defaults,
	.get_properties = cs_properties,
	.get_width = cs_width,
	.get_height = cs_height,
	.video_tick = cs_tick,
	.video_render = cs_render,
	.video_get_color_space = cs_color_space,
};

bool obs_module_load(void)
{
	if (csrt_abi_version() != CSRT_ABI_VERSION) {
		LOG(LOG_ERROR, "compositesim_rt.dll ABI %u, expected %u", csrt_abi_version(), CSRT_ABI_VERSION);
		return false;
	}
#ifdef _WIN32
	WSADATA wsa;
	g_wsa = WSAStartup(MAKEWORD(2, 2), &wsa) == 0;
#endif
	obs_register_source(&cs_filter);
	return true;
}

void obs_module_unload(void)
{
	/* フィルタはすべて捨てられている (残っていれば止めるだけ) */
	cs_lock(&g_osc);
	struct osc_rx *rx = g_osc_rx;
	g_osc_rx = NULL;
	g_osc_head = NULL;
	cs_unlock(&g_osc);
	while (rx) {
		struct osc_rx *next = rx->next;
		osc_close(rx);
		rx = next;
	}
#ifdef _WIN32
	if (g_wsa)
		WSACleanup();
#endif
}

const char *obs_module_description(void)
{
	return "CompositeSim: composite video (NTSC-J) circuit simulation filter";
}
