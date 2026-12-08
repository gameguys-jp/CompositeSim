/*
 * obs_smoke.c — OBS の GUI を開かずにフィルタを確かめる (libobs を直接使う。PLAN §13)。
 *
 *   obs_smoke OBS_DIR PLUGIN_DIR IMAGE OUT_PREFIX [PRESET] [SECONDS] [KEY=VALUE ...]
 *
 * KEY=VALUE はフィルタの設定 (例 aspect=1、low_latency=true、length=30)。
 * OBS_DIR (入っている OBS、例 "C:\Program Files\obs-studio") の libobs と画像のソース (image-source) を読み、
 * PLUGIN_DIR (build.ps1 の build\compositesim) のフィルタを IMAGE の画像のソースにかけて 1920 × 1080・60 fps で回す。
 * 出力のフレームを OUT_PREFIX_a.ppm (SECONDS の半分、既定の設定)、OUT_PREFIX_b.ppm (最後、途中で色相 +90° と雑音
 * 30 mV に変えた後) に書く。フィルタの記録 ([compositesim] の行) を標準出力に出す。
 * 実行は OBS の bin\64bit を PATH に入れて (obs.dll と依存の DLL)。
 */
#include <obs.h>
#include <util/base.h>
#include <util/platform.h>

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#endif

static volatile long g_frames;
static long g_want[2];
static const char *g_out[2];
static volatile long g_done[2];

static void log_handler(int level, const char *fmt, va_list args, void *param)
{
	(void)param;
	char buf[4096];
	vsnprintf(buf, sizeof buf, fmt, args);
	if (level <= LOG_WARNING || strstr(buf, "[compositesim]"))
		printf("%s%s\n", level <= LOG_WARNING ? "! " : "", buf);
	fflush(stdout);
}

static void write_ppm(const char *path, const struct video_data *frame, uint32_t w, uint32_t h)
{
	FILE *fp = fopen(path, "wb");
	if (!fp)
		return;
	fprintf(fp, "P6\n%u %u\n255\n", w, h);
	for (uint32_t y = 0; y < h; y++) {
		const uint8_t *row = frame->data[0] + (size_t)y * frame->linesize[0];
		for (uint32_t x = 0; x < w; x++) {
			const uint8_t rgb[3] = {row[4 * x + 2], row[4 * x + 1], row[4 * x]}; /* BGRA */
			fwrite(rgb, 1, 3, fp);
		}
	}
	fclose(fp);
}

static void raw_cb(void *param, struct video_data *frame)
{
	(void)param;
	long n = InterlockedIncrement(&g_frames);
	for (int i = 0; i < 2; i++) {
		if (n == g_want[i]) {
			write_ppm(g_out[i], frame, 1920, 1080);
			InterlockedExchange(&g_done[i], 1);
		}
	}
}

static obs_module_t *open_module(const char *dll, const char *data)
{
	obs_module_t *m = NULL;
	int r = obs_open_module(&m, dll, data);
	if (r != MODULE_SUCCESS || !obs_init_module(m)) {
		printf("! module %s: %d\n", dll, r);
		return NULL;
	}
	return m;
}

int main(int argc, char **argv)
{
	if (argc < 5) {
		fprintf(stderr, "obs_smoke OBS_DIR PLUGIN_DIR IMAGE OUT_PREFIX [PRESET] [SECONDS] [KEY=VALUE ...]\n");
		return 2;
	}
	const char *obs_dir = argv[1], *plugin = argv[2], *image = argv[3], *prefix = argv[4];
	const char *preset = argc > 5 ? argv[5] : "240p";
	const double seconds = argc > 6 ? atof(argv[6]) : 20.0;
	char a[1024], b[1024], p1[1024], p2[1024];
	snprintf(a, sizeof a, "%s_a.ppm", prefix);
	snprintf(b, sizeof b, "%s_b.ppm", prefix);
	g_out[0] = a;
	g_out[1] = b;
	g_want[0] = (long)(seconds * 30);
	g_want[1] = (long)(seconds * 60);

	base_set_log_handler(log_handler, NULL);
	if (!obs_startup("en-US", NULL, NULL))
		return 1;
	struct obs_video_info ovi = {0};
	char gm[1024]; /* 名前だけだと exe の場所と System32 しか探さない */
	snprintf(gm, sizeof gm, "%s/bin/64bit/libobs-d3d11.dll", obs_dir);
	ovi.graphics_module = gm;
	ovi.fps_num = 60;
	ovi.fps_den = 1;
	ovi.base_width = ovi.output_width = 1920;
	ovi.base_height = ovi.output_height = 1080;
	ovi.output_format = VIDEO_FORMAT_BGRA;
	ovi.gpu_conversion = true;
	ovi.colorspace = VIDEO_CS_709;
	ovi.range = VIDEO_RANGE_FULL;
	ovi.scale_type = OBS_SCALE_BICUBIC;
	int r = obs_reset_video(&ovi);
	if (r != OBS_VIDEO_SUCCESS) {
		printf("! obs_reset_video %d\n", r);
		return 1;
	}
	struct obs_audio_info ai = {48000, SPEAKERS_STEREO};
	obs_reset_audio(&ai);

	snprintf(p1, sizeof p1, "%s/obs-plugins/64bit/image-source.dll", obs_dir);
	snprintf(p2, sizeof p2, "%s/data/obs-plugins/image-source", obs_dir);
	if (!open_module(p1, p2))
		return 1;
	snprintf(p1, sizeof p1, "%s/bin/64bit/compositesim.dll", plugin);
	snprintf(p2, sizeof p2, "%s/data", plugin);
	if (!open_module(p1, p2))
		return 1;

	obs_data_t *is = obs_data_create();
	obs_data_set_string(is, "file", image);
	obs_source_t *src = obs_source_create("image_source", "image", is, NULL);
	obs_data_release(is);
	obs_data_t *fs = obs_data_create();
	obs_data_set_string(fs, "preset", preset);
	for (int i = 7; i < argc; i++) { /* KEY=VALUE (true/false は真偽、aspect は整数、ほかは小数) */
		char key[256];
		const char *eq = strchr(argv[i], '=');
		if (!eq || eq - argv[i] >= (int)sizeof key)
			continue;
		snprintf(key, sizeof key, "%.*s", (int)(eq - argv[i]), argv[i]);
		if (!strcmp(eq + 1, "true") || !strcmp(eq + 1, "false"))
			obs_data_set_bool(fs, key, eq[1] == 't');
		else if (!strcmp(key, "aspect"))
			obs_data_set_int(fs, key, atoi(eq + 1));
		else
			obs_data_set_double(fs, key, atof(eq + 1));
	}
	obs_source_t *flt = obs_source_create("compositesim_filter", "composite", fs, NULL);
	obs_source_filter_add(src, flt);
	printf("filter %s: %ux%u\n", obs_source_get_display_name("compositesim_filter"), obs_source_get_width(src),
	       obs_source_get_height(src));

	/* プロパティ (UI) の組み立て: 項目の数と、回路の選択肢 */
	obs_properties_t *props = obs_source_properties(flt);
	int n_props = 0;
	for (obs_property_t *p = obs_properties_first(props); p; obs_property_next(&p))
		n_props++;
	obs_property_t *pl = obs_properties_get(props, "preset");
	printf("properties %d (top level), presets:", n_props);
	for (size_t i = 0; pl && i < obs_property_list_item_count(pl); i++)
		printf(" %s=\"%s\"", obs_property_list_item_string(pl, i), obs_property_list_item_name(pl, i));
	printf("\n");
	obs_properties_destroy(props);

	obs_set_output_source(0, src);
	obs_add_raw_video_callback(NULL, raw_cb, NULL);

	const uint64_t t0 = os_gettime_ns();
	bool changed = false;
	while (!g_done[1] && os_gettime_ns() - t0 < (uint64_t)((seconds + 30) * 1e9)) {
		os_sleep_ms(50);
		if (!changed && g_done[0]) {
			obs_data_set_double(fs, "hue", 90.0);
			obs_data_set_double(fs, "noise", 30.0);
			obs_source_update(flt, fs);
			changed = true;
		}
	}
	printf("frames %ld, written %ld %ld\n", g_frames, g_done[0], g_done[1]);

	obs_remove_raw_video_callback(raw_cb, NULL);
	obs_set_output_source(0, NULL);
	obs_source_filter_remove(src, flt);
	obs_source_release(flt);
	obs_source_release(src);
	obs_data_release(fs);
	obs_shutdown();
	return g_done[1] ? 0 : 1;
}
