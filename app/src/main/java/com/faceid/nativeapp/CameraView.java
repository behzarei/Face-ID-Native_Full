package com.faceid.nativeapp;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.view.View;

import java.util.ArrayList;
import java.util.Locale;

/** Draws the camera picture and everything on top of it (circles, labels, oval guide, progress ring, banners). */
final class CameraView extends View {

    static final class FaceVis {
        float x, y, w, h;
        int color;
        String label;
    }

    /** Everything needed to draw one processed picture. */
    static final class Vis {
        Bitmap bmp;
        int w, h;
        boolean debug;
        float fps;
        final ArrayList<FaceVis> faces = new ArrayList<FaceVis>();
        String banner;
        int bannerColor;
        boolean enroll, capturing, waiting;
        String stepKey, topText, bottomText, debug1, debug2;
        int topColor, total;
    }

    private volatile Vis cur;
    private volatile String message = "Starting...";
    private final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint bmpPaint = new Paint(Paint.FILTER_BITMAP_FLAG);

    CameraView(Context c) {
        super(c);
        p.setTypeface(Typeface.DEFAULT_BOLD);
    }

    void setVis(Vis v) { cur = v; postInvalidate(); }

    void setMessage(String m) { message = m; if (m != null) cur = null; postInvalidate(); }

    private void text(Canvas c, String s, float x, float y, float size, int color) {
        p.setStyle(Paint.Style.FILL);
        p.setTextSize(size);
        p.setColor(color);
        c.drawText(s, x, y, p);
    }

    private void centerText(Canvas c, String s, float cx, float y, float size, int color) {
        p.setTextSize(size);
        float w = p.measureText(s);
        text(c, s, cx - w / 2, y, size, color);
    }

    @Override
    protected void onDraw(Canvas c) {
        c.drawColor(Color.rgb(30, 30, 30));
        Vis v = cur;
        float vw = getWidth(), vh = getHeight();
        if (v == null || v.bmp == null) {
            String m = message != null ? message : "";
            float y = vh / 2 - 20;
            for (String line : m.split("\n")) {
                centerText(c, line, vw / 2, y, 34f, Color.WHITE);
                y += 44;
            }
            return;
        }
        float sc = Math.min(vw / v.w, vh / v.h);
        float ox = (vw - v.w * sc) / 2, oy = (vh - v.h * sc) / 2;
        RectF img = new RectF(ox, oy, ox + v.w * sc, oy + v.h * sc);
        c.drawBitmap(v.bmp, null, img, bmpPaint);
        float k = Math.max(0.6f, img.height() / 720f);           // text / line size scale

        if (v.enroll) drawEnroll(c, v, img, sc, k);
        else drawRecognition(c, v, img, sc, k);

        if (v.debug) {
            p.setTextAlign(Paint.Align.RIGHT);
            text(c, String.format(Locale.US, "%.1f fps", v.fps), img.right - 10, img.top + (v.enroll ? 76 * k : 28 * k), 18 * k, Color.YELLOW);
            p.setTextAlign(Paint.Align.LEFT);
        }
    }

    // -------------------------------------------------------------- recognition mode
    private void drawRecognition(Canvas c, Vis v, RectF img, float sc, float k) {
        for (FaceVis f : v.faces) {
            float cx = img.left + (f.x + f.w / 2) * sc, cy = img.top + (f.y + f.h / 2) * sc;
            float r = Math.max(f.w, f.h) * 0.62f * sc;
            p.setStyle(Paint.Style.STROKE);
            p.setStrokeWidth(4 * k);
            p.setColor(f.color);
            c.drawCircle(cx, cy, r, p);
            // label
            float ts = 20 * k;
            p.setStyle(Paint.Style.FILL);
            p.setTextSize(ts);
            float tw = p.measureText(f.label);
            float lx = Math.max(img.left, Math.min(cx - r, img.right - tw - 10));
            float ly = Math.max(img.top + ts + 8, cy - r - 10 * k);
            p.setColor(Color.BLACK);
            c.drawRect(lx - 4, ly - ts - 2, lx + tw + 6, ly + 8, p);
            text(c, f.label, lx, ly, ts, f.color);
        }
        // bottom banner
        float bh = 50 * k;
        p.setStyle(Paint.Style.FILL);
        p.setColor(Color.BLACK);
        c.drawRect(img.left, img.bottom - bh, img.right, img.bottom, p);
        text(c, v.banner != null ? v.banner : "", img.left + 15, img.bottom - 15 * k, 28 * k, v.bannerColor);
    }

    // -------------------------------------------------------------- guided face save
    private void drawEnroll(Canvas c, Vis v, RectF img, float sc, float k) {
        float ocx = img.left + v.w / 2f * sc;
        float ocy = img.top + (float) (FaceEngine.OV_CY * v.h) * sc;
        float rx = (float) (FaceEngine.OV_RX * v.h) * sc, ry = (float) (FaceEngine.OV_RY * v.h) * sc;
        RectF oval = new RectF(ocx - rx, ocy - ry, ocx + rx, ocy + ry);

        // dim everything outside the oval
        Path dim = new Path();
        dim.setFillType(Path.FillType.EVEN_ODD);
        dim.addRect(img, Path.Direction.CW);
        dim.addOval(oval, Path.Direction.CW);
        p.setStyle(Paint.Style.FILL);
        p.setColor(Color.argb(180, 0, 0, 0));
        c.drawPath(dim, p);

        p.setStyle(Paint.Style.STROKE);
        p.setStrokeWidth(4 * k);
        p.setColor(v.capturing ? FaceEngine.GREEN : Color.WHITE);
        c.drawOval(oval, p);

        // progress ring made of ticks
        final int TICKS = 72;
        float frac = Math.min(1f, v.total / (float) FaceEngine.TOTAL);
        p.setStrokeWidth(4 * k);
        for (int i = 0; i < TICKS; i++) {
            double a = 2 * Math.PI * i / TICKS - Math.PI / 2;
            float ca = (float) Math.cos(a), sa = (float) Math.sin(a);
            p.setColor(i < frac * TICKS ? FaceEngine.GREEN : Color.rgb(110, 110, 110));
            c.drawLine(ocx + (rx + 10 * k) * ca, ocy + (ry + 10 * k) * sa, ocx + (rx + 24 * k) * ca, ocy + (ry + 24 * k) * sa, p);
        }

        // direction arrow
        if (!v.waiting && !v.capturing && v.stepKey != null) {
            float x1 = ocx, y1 = ocy, x2 = ocx, y2 = ocy;
            if (v.stepKey.equals("left")) { x1 = ocx - rx - 40 * k; x2 = ocx - rx - 100 * k; }
            else if (v.stepKey.equals("right")) { x1 = ocx + rx + 40 * k; x2 = ocx + rx + 100 * k; }
            else if (v.stepKey.equals("up")) { y1 = ocy - ry - 40 * k; y2 = ocy - ry - 90 * k; }
            else if (v.stepKey.equals("down")) { y1 = ocy + ry + 40 * k; y2 = ocy + ry + 90 * k; }
            if (x1 != x2 || y1 != y2) arrow(c, x1, y1, x2, y2, 6 * k);
        }

        // banners
        p.setStyle(Paint.Style.FILL);
        p.setColor(Color.BLACK);
        c.drawRect(img.left, img.top, img.right, img.top + 48 * k, p);
        centerText(c, v.topText != null ? v.topText : "", (img.left + img.right) / 2, img.top + 34 * k, 28 * k, v.topColor);
        c.drawRect(img.left, img.bottom - 44 * k, img.right, img.bottom, p);
        text(c, v.bottomText != null ? v.bottomText : "", img.left + 15, img.bottom - 14 * k, 22 * k, Color.YELLOW);
        if (v.debug1 != null) text(c, v.debug1, img.left + 15, img.top + 78 * k, 18 * k, Color.YELLOW);
        if (v.debug2 != null) text(c, v.debug2, img.left + 15, img.top + 102 * k, 18 * k, Color.YELLOW);
    }

    private void arrow(Canvas c, float x1, float y1, float x2, float y2, float w) {
        double a = Math.atan2(y2 - y1, x2 - x1);
        float h = w * 3;
        p.setColor(Color.YELLOW);
        p.setStyle(Paint.Style.STROKE);
        p.setStrokeWidth(w);
        p.setStrokeCap(Paint.Cap.ROUND);
        c.drawLine(x1, y1, x2, y2, p);
        Path head = new Path();
        head.moveTo(x2, y2);
        head.lineTo((float) (x2 - h * Math.cos(a - 0.5)), (float) (y2 - h * Math.sin(a - 0.5)));
        head.lineTo((float) (x2 - h * Math.cos(a + 0.5)), (float) (y2 - h * Math.sin(a + 0.5)));
        head.close();
        p.setStyle(Paint.Style.FILL);
        c.drawPath(head, p);
        p.setStrokeCap(Paint.Cap.BUTT);
    }
}
