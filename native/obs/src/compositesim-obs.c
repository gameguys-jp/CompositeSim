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
 */
#include <obs-module.h>
#include <graphics/vec4.h>
#include <util/dstr.h>
#include <util/platform.h>

#include <stdio.h>
#include <string.h>

#include "compositesim_rt.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
typedef SRWLOCK cs_lock_t;
typedef HANDLE cs_thread_t;
#define cs_lock_init(l) InitializeSRWLock(l)
#define cs_lock(l) AcquireSRWLockExclusive(l)
#define cs_unlock(l) ReleaseSRWLockExclusive(l)
#define cs_lock_free(l) ((void)(l))
#else
#include <pthread.h>
typedef pthread_mutex_t cs_lock_t;
typedef pthread_t cs_thread_t;
#define cs_lock_init(l) pthread_mutex_init(l, NULL)
#define cs_lock(l) pthread_mutex_lock(l)
#define cs_unlock(l) pthread_mutex_unlock(l)
#define cs_lock_free(l) pthread_mutex_destroy(l)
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
}

static bool reset_clicked(obs_properties_t *props, obs_property_t *p, void *data)
{
	struct csf *f = data;
	if (!f)
		return false;
	obs_data_t *s = obs_source_get_settings(f->ctx);
	for (size_t i = 0; i < NP; i++)
		obs_data_unset_user_value(s, PD[i].key);
	obs_source_update(f->ctx, s);
	obs_data_release(s);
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
	UNUSED_PARAMETER(seconds);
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
	obs_register_source(&cs_filter);
	return true;
}

const char *obs_module_description(void)
{
	return "CompositeSim: composite video (NTSC-J) circuit simulation filter";
}
