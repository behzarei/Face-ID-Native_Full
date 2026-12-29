package com.faceid.nativeapp;

import org.json.JSONObject;
import org.opencv.core.Mat;
import org.opencv.core.MatOfInt;
import org.opencv.imgcodecs.Imgcodecs;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Saved faces: names.json + one .bin file of 128-float embeddings per ID (like the Python version). */
final class Db {
    static final int TOPK = 5;                 // average of the best K photos of each person
    static final double THRESHOLD = 0.50;      // similarity needed to accept a face
    static final double MARGIN = 0.06;         // best must beat the 2nd best by this much

    static final class Match {
        boolean ok;
        String id, name;
        double best;
    }

    private final File dir;
    private final File namesFile;
    private final LinkedHashMap<String, String> names = new LinkedHashMap<String, String>();
    private final ArrayList<float[]> rows = new ArrayList<float[]>();     // normalized embeddings
    private final ArrayList<String> rowIds = new ArrayList<String>();

    Db(File dir) {
        this.dir = dir;
        dir.mkdirs();
        namesFile = new File(dir, "names.json");
        load();
        cleanup();
    }

    private File bin(String id) { return new File(dir, id + ".bin"); }

    private static String readAll(File f) throws Exception {
        FileInputStream in = new FileInputStream(f);
        try {
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            byte[] buf = new byte[4096];
            int n;
            while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
            return out.toString("UTF-8");
        } finally { in.close(); }
    }

    private synchronized void load() {
        names.clear();
        try {
            if (namesFile.exists()) {
                JSONObject o = new JSONObject(readAll(namesFile));
                ArrayList<String> keys = new ArrayList<String>();
                Iterator<String> it = o.keys();
                while (it.hasNext()) keys.add(it.next());
                for (String k : keys) if (bin(k).exists()) names.put(k, o.getString(k));
            }
        } catch (Exception e) { /* start empty */ }
        rebuildIndex();
    }

    private synchronized void save() {
        try {
            JSONObject o = new JSONObject();
            for (Map.Entry<String, String> e : names.entrySet()) o.put(e.getKey(), e.getValue());
            FileOutputStream out = new FileOutputStream(namesFile);
            try { out.write(o.toString(2).getBytes("UTF-8")); } finally { out.close(); }
        } catch (Exception e) { /* ignore */ }
    }

    /** Remove files that belong to nobody (cancelled saves, crashes). */
    private synchronized void cleanup() {
        File[] list = dir.listFiles();
        if (list != null) {
            for (File f : list) {
                String n = f.getName();
                if (n.equals("names.json")) continue;
                int dot = n.indexOf('.');
                String base = dot >= 0 ? n.substring(0, dot) : n;
                if (!names.containsKey(base)) deleteRec(f);
            }
        }
        save();
    }

    private static void deleteRec(File f) {
        if (f.isDirectory()) {
            File[] c = f.listFiles();
            if (c != null) for (File x : c) deleteRec(x);
        }
        f.delete();
    }

    private float[][] readBin(String id) throws Exception {
        DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(bin(id))));
        try {
            int n = in.readInt();
            float[][] a = new float[n][128];
            for (int i = 0; i < n; i++) for (int j = 0; j < 128; j++) a[i][j] = in.readFloat();
            return a;
        } finally { in.close(); }
    }

    private synchronized void rebuildIndex() {
        rows.clear();
        rowIds.clear();
        for (String id : names.keySet()) {
            try {
                float[][] a = readBin(id);
                for (float[] r : a) {
                    rows.add(normalize(r));
                    rowIds.add(id);
                }
            } catch (Exception e) { /* skip broken file */ }
        }
    }

    static float[] normalize(float[] v) {
        double s = 0;
        for (float x : v) s += (double) x * x;
        double n = Math.sqrt(s) + 1e-9;
        float[] o = new float[v.length];
        for (int i = 0; i < v.length; i++) o[i] = (float) (v[i] / n);
        return o;
    }

    synchronized boolean has(String id) { return names.containsKey(id); }
    synchronized String nameOf(String id) { return names.get(id); }
    synchronized int size() { return names.size(); }

    synchronized ArrayList<String> sortedIds() {
        ArrayList<String> ids = new ArrayList<String>(names.keySet());
        Collections.sort(ids, new Comparator<String>() {
            public int compare(String a, String b) {
                try { return Integer.valueOf(a).compareTo(Integer.valueOf(b)); }
                catch (Exception e) { return a.compareTo(b); }
            }
        });
        return ids;
    }

    /** Save a new person: embeddings + the aligned 112x112 photos. */
    synchronized void add(String id, String name, List<float[]> feats, List<Mat> crops) throws Exception {
        DataOutputStream out = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(bin(id))));
        try {
            out.writeInt(feats.size());
            for (float[] f : feats) for (int j = 0; j < 128; j++) out.writeFloat(f[j]);
        } finally { out.close(); }
        File folder = new File(dir, id);
        deleteRec(folder);
        folder.mkdirs();
        for (int i = 0; i < crops.size(); i++) {
            Imgcodecs.imwrite(new File(folder, String.format("%02d.jpg", i)).getAbsolutePath(), crops.get(i),
                    new MatOfInt(Imgcodecs.IMWRITE_JPEG_QUALITY, 95));
        }
        names.put(id, name);
        save();
        rebuildIndex();
    }

    synchronized String remove(String id) {
        String old = names.remove(id);
        deleteRec(new File(dir, id));
        bin(id).delete();
        save();
        rebuildIndex();
        return old;
    }

    /** Port of match_feature() from the Python version. */
    synchronized Match match(float[] feat) {
        Match m = new Match();
        if (rows.isEmpty()) return m;
        float[] f = normalize(feat);
        HashMap<String, ArrayList<Double>> sims = new HashMap<String, ArrayList<Double>>();
        for (int i = 0; i < rows.size(); i++) {
            float[] r = rows.get(i);
            double d = 0;
            for (int j = 0; j < 128; j++) d += (double) r[j] * f[j];
            String id = rowIds.get(i);
            ArrayList<Double> l = sims.get(id);
            if (l == null) { l = new ArrayList<Double>(); sims.put(id, l); }
            l.add(d);
        }
        String bestId = null;
        double best = -2, second = -1.0;
        for (Map.Entry<String, ArrayList<Double>> e : sims.entrySet()) {
            ArrayList<Double> l = e.getValue();
            Collections.sort(l);
            int k = Math.min(TOPK, l.size());
            double sum = 0;
            for (int i = l.size() - k; i < l.size(); i++) sum += l.get(i);
            double score = sum / k;
            if (score > best) { second = Math.max(second, best); best = score; bestId = e.getKey(); }
            else if (score > second) second = score;
        }
        m.best = best;
        m.ok = bestId != null && best >= THRESHOLD && (best - second) >= MARGIN && names.containsKey(bestId);
        if (m.ok) { m.id = bestId; m.name = names.get(bestId); }
        return m;
    }
}
