/* Convert planar RGB bytes to the float32 tensor consumed by CVI_NN_Forward. */
void expand_planar_rgb(const unsigned char *pixels, float *out, unsigned long count)
{
    for (unsigned long i = 0; i < count; ++i)
        out[i] = (float)pixels[i];
}

static unsigned char clipped(int x)
{
    return (unsigned char)(x < 0 ? 0 : x > 255 ? 255 : x);
}

/* Centre four samples in each target pixel. Source planes are YUV420P. */
void downsample_yuv420(const unsigned char *y, const unsigned char *u, const unsigned char *v,
                       int ys, int us, int vs, int sw, int sh, int dw, int dh, int full,
                       float *out, unsigned char *rgb)
{
    int count = dw * dh;
    for (int j = 0; j < dh; ++j) {
        int py[2] = {(4*j+1)*sh/(4*dh), (4*j+3)*sh/(4*dh)};
        for (int i = 0; i < dw; ++i) {
            int px[2] = {(4*i+1)*sw/(4*dw), (4*i+3)*sw/(4*dw)};
            int yy=0, uu=0, vv=0;
            for (int b=0;b<2;++b) for (int a=0;a<2;++a) {
                yy += y[py[b]*ys + px[a]];
                uu += u[(py[b]/2)*us + px[a]/2];
                vv += v[(py[b]/2)*vs + px[a]/2];
            }
            yy=(yy+2)/4; uu=(uu+2)/4-128; vv=(vv+2)/4-128;
            int c=full ? yy*256 : (yy-16)*298;
            int k=j*dw+i;
            out[k]       = rgb[3*k]   = clipped((c+(full?359:409)*vv+128)>>8);
            out[k+count] = rgb[3*k+1] = clipped((c-(full?88:100)*uu-(full?183:208)*vv+128)>>8);
            out[k+2*count]=rgb[3*k+2] = clipped((c+(full?454:516)*uu+128)>>8);
        }
    }
}
