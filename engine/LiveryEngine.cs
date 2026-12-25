// Fast processor engine of DRO2 Livery Painter: does the heavy steps of livery_gen.py.
// Does the heavy steps - placing layers (greedy) and masks, polishing all layers together (joint), pruning (prune) and
// drawing the result (render) - on all processor cores. Only the pixels a layer really
// touches are visited and the gradients are written out by hand.
//
// Build (compiler is part of every Windows): installer/build.py engine
// Usage: LiveryEngine.exe job.bin result.bin [live.bin]     (named arrays, see Bin; progress goes to stdout,
//        pictures of the unfinished work go to live.bin, see Live)
// Language level: C# 5 (csc of .NET Framework 4).
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Threading;
using System.Threading.Tasks;

static class Bin   // file = int32 count, then per array: int32 name length, name, int32 type (0 float, 1 int32), int32 length, data
{
    public static Dictionary<string, Array> Read(string path)
    {
        var d = new Dictionary<string, Array>();
        using (var r = new BinaryReader(File.OpenRead(path)))
        {
            int n = r.ReadInt32();
            for (int i = 0; i < n; i++)
            {
                string name = Encoding.ASCII.GetString(r.ReadBytes(r.ReadInt32()));
                int type = r.ReadInt32(), len = r.ReadInt32();
                byte[] raw = r.ReadBytes(len * 4);
                Array a = type == 0 ? (Array)new float[len] : new int[len];
                Buffer.BlockCopy(raw, 0, a, 0, raw.Length);
                d[name] = a;
            }
        }
        return d;
    }

    public static void Write(string path, Dictionary<string, Array> d)
    {
        using (var w = new BinaryWriter(File.Create(path)))
        {
            w.Write(d.Count);
            foreach (var kv in d)
            {
                byte[] nm = Encoding.ASCII.GetBytes(kv.Key);
                w.Write(nm.Length); w.Write(nm);
                w.Write(kv.Value is float[] ? 0 : 1); w.Write(kv.Value.Length);
                byte[] raw = new byte[kv.Value.Length * 4];
                Buffer.BlockCopy(kv.Value, 0, raw, 0, raw.Length);
                w.Write(raw);
            }
        }
    }
}

struct Rng   // xorshift64*
{
    ulong s;
    public Rng(ulong seed) { s = seed * 0x9E3779B97F4A7C15UL + 0xD1B54A32D192ED03UL; if (s == 0) s = 1; Next(); Next(); }
    ulong Next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 2685821657736338717UL; }
    public float U() { return (Next() >> 40) * (1f / 16777216f); }
    public int I(int n) { return (int)((Next() >> 33) % (ulong)n); }
    public float N() { return (float)(Math.Sqrt(-2 * Math.Log(1 - (Next() >> 11) * (1.0 / 9007199254740992.0))) * Math.Cos(2 * Math.PI * U())); }
}

/// Shape kinds (type, visible part of the texture square, arc parameters) - copied from the sticker bank of livery_gen.py.
sealed class Bank
{
    public const int Ellipse = 0, Rect = 2, Tri = 3, Line = 4, Arc = 5;
    public int[] Type; public float[] Ext, Arcs; public bool[] IsLine;
    public float LineT, LineL, TriA, TriB, ArcT, Ratio, Thick, MaxValue;

    public Bank(Dictionary<string, Array> d)
    {
        Type = (int[])d["bank_type"]; Ext = (float[])d["bank_ext"]; Arcs = (float[])d["bank_arc"];
        IsLine = Array.ConvertAll((int[])d["bank_line"], v => v != 0);
        var c = (float[])d["consts"];
        LineT = c[0]; LineL = 1 - LineT; TriA = c[1]; TriB = c[2]; ArcT = c[3]; Ratio = c[4]; Thick = c[5]; MaxValue = c[6];
    }

    public float RyCap(float rx) { return Math.Min(Ratio * 2 * rx, Thick) / (2 * LineT); }
}

/// One layer prepared for rasterising.
struct Geo
{
    public int Kind, Type;
    public float Cx, Cy, Rx, Ry, C, S;
    public float X0, X1, Y0, Y1;            // visible extent in the layer's own axes, without margin

    public Geo(Bank b, float cx, float cy, float rx, float ry, float th, int kind)
    {
        Kind = kind; Type = b.Type[kind]; Cx = cx; Cy = cy; Rx = rx; Ry = ry;
        C = (float)Math.Cos(th); S = (float)Math.Sin(th);
        X0 = b.Ext[kind * 4] * rx; X1 = b.Ext[kind * 4 + 1] * rx; Y0 = b.Ext[kind * 4 + 2] * ry; Y1 = b.Ext[kind * 4 + 3] * ry;
    }

    /// Bounding box in canvas coordinates grown by m.
    public void Box(float m, out float x0, out float y0, out float x1, out float y1)
    {
        float mx = (X0 + X1) / 2, my = (Y0 + Y1) / 2, hx = (X1 - X0) / 2 + m, hy = (Y1 - Y0) / 2 + m;
        float cx = Cx + C * mx - S * my, cy = Cy + S * mx + C * my;
        float ex = Math.Abs(C) * hx + Math.Abs(S) * hy, ey = Math.Abs(S) * hx + Math.Abs(C) * hy;
        x0 = cx - ex; x1 = cx + ex; y0 = cy - ey; y1 = cy + ey;
    }

    /// Part of the row (dy from the centre) that can be covered: lo..hi in dx. False = nothing.
    public bool Row(float dy, float m, out float lo, out float hi)
    {
        lo = -1e9f; hi = 1e9f;
        // X0 - m <= dx * C + dy * S <= X1 + m   and   Y0 - m <= -dx * S + dy * C <= Y1 + m
        return Cut(C, dy * S, X0 - m, X1 + m, ref lo, ref hi) && Cut(-S, dy * C, Y0 - m, Y1 + m, ref lo, ref hi);
    }

    static bool Cut(float k, float b, float a0, float a1, ref float lo, ref float hi)
    {
        if (Math.Abs(k) < 1e-5f) return b >= a0 && b <= a1;
        float p = (a0 - b) / k, q = (a1 - b) / k;
        if (p > q) { float t = p; p = q; q = t; }
        if (p > lo) lo = p;
        if (q < hi) hi = q;
        return lo <= hi;
    }
}

/// A mask only erases, so nothing in the preview shows that it reaches far beyond the figure - but in the game it moves the
/// centre of the sticker and blows up its frame. The part that sticks out of the box is cut off, the other end stays put.
static class MaskBox
{
    public static void Fit(float[] box, float th, ref float cx, ref float cy, ref float rx, ref float ry)
    {
        float c = (float)Math.Cos(th), s = (float)Math.Sin(th);
        for (int step = 0; step < 12; step++)
        {
            float ex = Math.Abs(c) * rx + Math.Abs(s) * ry, ey = Math.Abs(s) * rx + Math.Abs(c) * ry;      // the frame the game sees
            float l = box[0] - cx + ex, t = box[1] - cy + ey, r = cx + ex - box[2], b = cy + ey - box[3], over = Math.Max(Math.Max(l, r), Math.Max(t, b));
            if (over < 0.01f) return;
            float nx = over == l ? -1 : over == r ? 1 : 0, ny = nx != 0 ? 0 : over == t ? -1 : 1;
            float kx = c * nx + s * ny, ky = -s * nx + c * ny;             // how much each axis of the mask points out there
            bool first = Math.Abs(kx) * rx >= Math.Abs(ky) * ry; float k = first ? kx : ky, size = first ? rx : ry;
            float cut = Math.Min(over / Math.Abs(k), 1.8f * size) / 2, move = k > 0 ? -cut : cut;
            if (first) { rx = Math.Max(2, rx - cut); cx += c * move; cy += s * move; }
            else { ry = Math.Max(2, ry - cut); cx -= s * move; cy += c * move; }
        }
    }
}

struct Grad { public float X, Y, Rx, Ry; }     // derivative of the distance by the local point and the half sizes

static class Sdf
{
    /// Signed distance (canvas px, positive inside) at local point x, y.
    public static float Dist(Bank b, ref Geo g, float x, float y)
    {
        switch (g.Type)
        {
            case Bank.Ellipse:
            {
                float a = x / g.Rx, c = y / g.Ry, a2 = a / g.Rx, c2 = c / g.Ry;
                return (1 - a * a - c * c) / (2 * (float)Math.Sqrt(a2 * a2 + c2 * c2 + 1e-12f) + 1e-6f);
            }
            case Bank.Rect: return Math.Min(g.Rx - Math.Abs(x), g.Ry - Math.Abs(y));
            case Bank.Tri:
            {
                float ya = b.TriA * g.Ry, yb = b.TriB * g.Ry, h = yb - ya, w = g.Rx, nl = (float)Math.Sqrt(h * h + w * w);
                return Math.Min(yb - y, (w * (y - ya) - h * Math.Abs(x)) / nl);
            }
            default: { Grad t; return Full(b, ref g, x, y, out t); }
        }
    }

    /// The same distance and its exact derivatives. The normaliser n depends on the shape too: without its share every curved
    /// shape is pulled in a little on every step and thousands of steps turn ellipses and lines into needles.
    public static float Full(Bank b, ref Geo g, float x, float y, out Grad o)
    {
        o = new Grad();
        switch (g.Type)
        {
            case Bank.Ellipse:
            {
                float a = x / g.Rx, c = y / g.Ry, a2 = a / g.Rx, c2 = c / g.Ry;
                float s = (float)Math.Sqrt(a2 * a2 + c2 * c2 + 1e-12f), n = 2 * s + 1e-6f, k = 2 / n;
                float dist = (1 - a * a - c * c) / n, e = dist / s;
                o.X = -k * a2 * (1 + e / (g.Rx * g.Rx)); o.Y = -k * c2 * (1 + e / (g.Ry * g.Ry));
                o.Rx = k * a2 * (a + 2 * e * a2 / g.Rx); o.Ry = k * c2 * (c + 2 * e * c2 / g.Ry);
                return dist;
            }
            case Bank.Rect:
            {
                float p = g.Rx - Math.Abs(x), q = g.Ry - Math.Abs(y);
                if (p < q) { o.X = x > 0 ? -1 : 1; o.Rx = 1; return p; }
                o.Y = y > 0 ? -1 : 1; o.Ry = 1; return q;
            }
            case Bank.Tri:
            {
                float ya = b.TriA * g.Ry, yb = b.TriB * g.Ry, h = yb - ya, w = g.Rx, nl = (float)Math.Sqrt(h * h + w * w);
                float ax = Math.Abs(x), side = (w * (y - ya) - h * ax) / nl, bot = yb - y, hr = b.TriB - b.TriA;
                if (bot < side) { o.Y = -1; o.Ry = b.TriB; return bot; }
                o.X = (x > 0 ? -h : h) / nl; o.Y = w / nl;
                o.Rx = ((y - ya) - side * w / nl) / nl;
                o.Ry = (-ax * hr - w * b.TriA - side * h * hr / nl) / nl;
                return side;
            }
            case Bank.Line:
            {
                float ax = Math.Abs(x), uu = Math.Max(ax / g.Rx - b.LineL, 0) / b.LineT, vv = y / g.Ry / b.LineT;
                float r = (float)Math.Sqrt(uu * uu + vv * vv + 1e-12f), a = b.LineT * g.Rx, c = b.LineT * g.Ry;
                float gu = uu / r / a, gv = vv / r / c, n = (float)Math.Sqrt(gu * gu + gv * gv + 1e-12f) + 1e-6f;
                float dist = (1 - r) / n, eu = uu / r, ev = vv / r, q = dist / (r * n);
                float du = -(eu + q * (gu * ev * ev / a - gv * eu * ev / c)) / n;      // by uu and vv
                float dv = -(ev + q * (gv * eu * eu / c - gu * eu * ev / a)) / n;
                if (uu > 0) { o.X = (x > 0 ? du : -du) / a; o.Rx = -du * ax / g.Rx / a; }
                o.Y = dv / c; o.Rx += dist * gu * gu / (g.Rx * n * n); o.Ry = -dv * y / g.Ry / c + dist * gv * gv / (g.Ry * n * n);
                return dist;
            }
            default:     // arc stroke with round caps
            {
                int k = g.Kind * 5;
                float uc = b.Arcs[k], vc = b.Arcs[k + 1], R = b.Arcs[k + 2], pa = b.Arcs[k + 3], pb = b.Arcs[k + 4];
                float u = x / g.Rx, v = y / g.Ry, du = u - uc, dv = v - vc;
                double phi = Math.Atan2(dv, du);
                float eu, ev, sg = 1, s, len;
                if (phi >= pa && phi <= pb)
                {
                    float r = (float)Math.Sqrt(du * du + dv * dv + 1e-12f);
                    sg = r > R ? 1 : -1; s = b.ArcT - Math.Abs(r - R); eu = du / r; ev = dv / r; len = r;
                }
                else
                {
                    float e1 = u - (uc + R * (float)Math.Cos(pa)), f1 = v - (vc + R * (float)Math.Sin(pa));
                    float e2 = u - (uc + R * (float)Math.Cos(pb)), f2 = v - (vc + R * (float)Math.Sin(pb));
                    if (e2 * e2 + f2 * f2 < e1 * e1 + f1 * f1) { e1 = e2; f1 = f2; }
                    float el = (float)Math.Sqrt(e1 * e1 + f1 * f1 + 1e-12f);
                    s = b.ArcT - el; eu = e1 / el; ev = f1 / el; len = el;
                }
                float gu = eu / g.Rx, gv = ev / g.Ry, n = (float)Math.Sqrt(gu * gu + gv * gv) + 1e-9f;
                float dist = s / n, q = dist / (len * n);
                float pu = -(sg * eu + q * (gu * ev * ev / g.Rx - gv * eu * ev / g.Ry)) / n;      // by u and v
                float pv = -(sg * ev + q * (gv * eu * eu / g.Ry - gu * eu * ev / g.Rx)) / n;
                o.X = pu / g.Rx; o.Y = pv / g.Ry;
                o.Rx = -pu * u / g.Rx + dist * gu * gu / (g.Rx * n * n); o.Ry = -pv * v / g.Ry + dist * gv * gv / (g.Ry * n * n);
                return dist;
            }
        }
    }

    // sigmoid by table: |t| >= Edge counts as fully outside / inside
    public const float Edge = 6f;
    const int TabN = 4096;
    static readonly float[] Tab = MakeTab();
    static float[] MakeTab()
    {
        var t = new float[TabN + 2];
        for (int i = 0; i < t.Length; i++) t[i] = (float)(1 / (1 + Math.Exp(-(i * (2 * Edge) / TabN - Edge))));
        return t;
    }
    public static float Sig(float t)
    {
        float f = (t + Edge) * (TabN / (2 * Edge));
        int i = (int)f;
        return Tab[i] + (Tab[i + 1] - Tab[i]) * (f - i);
    }
}

static class Program
{
    static int Main(string[] a)
    {
        CultureInfo.DefaultThreadCurrentCulture = Thread.CurrentThread.CurrentCulture = CultureInfo.InvariantCulture;
        if (a.Length < 2) { Console.WriteLine("engine 1"); return 0; }
        // the generator keeps our input open; when it is stopped or killed the input closes - then stop as well
        new Thread(() => { try { while (Console.In.Read() >= 0) { } } catch (IOException) { } Environment.Exit(3); }) { IsBackground = true }.Start();
        var d = Bin.Read(a[0]);
        var job = (int[])d["job"];            // 0: what to do, 1: threads
        var po = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, job[1]) };
        if (a.Length > 2) Live.Init(a[2], d);
        ThreadPool.SetMinThreads(job[1], 4);
        Dictionary<string, Array> r;
        switch (job[0])
        {
            case 0: r = new Greedy(d, po).Run(); break;
            case 1: r = new Joint(d, po).Run(); break;
            case 2: r = new Prune(d, po).Run(); break;
            case 3: r = new Masks(d, po).Run(); break;
            default: r = Render.Run(d, po); break;
        }
        Bin.Write(a[1], r);
        return 0;
    }

    public static void Say(string s) { Console.WriteLine(s); Console.Out.Flush(); }
}

// ------------------------------------------------------------------------------------------------ placing layers

/// Layer by layer: many random shapes, each group's best one is improved by small mutations, the winners are painted.
/// The gain of a shape comes from sums over its pixels; row prefix sums turn every row of a shape into two look-ups.
sealed unsafe class Greedy
{
    const int M = 10;     // maps: 0-2 R*W, 3 R.C*W, 4 W, 5-7 C*W, 8 |C|^2*W (summed over both backdrops), 9 error for sampling
    struct Cand { public float Cx, Cy, Rx, Ry, Th, Gain, R, G, B, A; public int Kind; }

    readonly Bank b; readonly ParallelOptions po;
    readonly int res, n, islands, tries, climb, perStep, maxLines, seed, pairs, palN;
    readonly float px, canvas, ellipseShare;
    readonly float[] T, C, W, Outline, Pal, PalPre; readonly int[] Low, NoLine, Fams, FamStart;
    readonly float[] P; readonly double[] rowErr;
    readonly bool[] palDark;
    int lines;
    static readonly float[] Opac = { 0.35f, 0.55f, 0.75f, 0.95f };

    public Greedy(Dictionary<string, Array> d, ParallelOptions po)
    {
        this.po = po; b = new Bank(d);
        var i = (int[])d["ints"]; var f = (float[])d["floats"];
        res = i[0]; n = i[1]; islands = i[2]; tries = i[3]; climb = i[4]; perStep = i[5]; maxLines = i[6]; seed = i[7];
        canvas = f[0]; ellipseShare = f[1]; px = canvas / res;
        T = (float[])d["target"]; C = (float[])d["canvas"]; W = (float[])d["weight"]; pairs = T.Length / (3 * res * res);
        Low = (int[])d["low"]; NoLine = (int[])d["noline"]; Outline = (float[])d["outline"];
        Fams = (int[])d["fams"]; FamStart = (int[])d["famstart"];
        Pal = (float[])d["pal"]; palN = Pal.Length / 3;
        if (palN > 0)
        {
            var lab = (float[])d["palmaps"];         // [K, res, res] share of every palette colour -> row prefix sums
            PalPre = new float[palN * res * (res + 1)];
            for (int k = 0; k < palN; k++) for (int y = 0; y < res; y++)
            {
                double s = 0;
                for (int x = 0; x < res; x++) { s += lab[(k * res + y) * res + x]; PalPre[(k * res + y) * (res + 1) + x + 1] = (float)s; }
            }
            palDark = new bool[palN];
            for (int k = 0; k < palN; k++) palDark[k] = Math.Max(Pal[k * 3], Math.Max(Pal[k * 3 + 1], Pal[k * 3 + 2])) <= b.MaxValue + 1e-6f;
        }
        P = new float[res * (res + 1) * M]; rowErr = new double[res];
        Parallel.For(0, res, po, y => Refresh(y, 0));
    }

    void Refresh(int y, int x0)
    {
        fixed (float* pp = P, t = T, c = C)
        {
            float* p = pp + (y * (res + 1) + x0) * M;
            double* s = stackalloc double[M];
            for (int k = 0; k < M; k++) s[k] = p[k];
            int hw = res * res;
            for (int x = x0; x < res; x++)
            {
                int q = y * res + x; float w = W[q];
                for (int a = 0; a < pairs; a++)
                {
                    float* tp = t + a * 3 * hw + q; float* cp = c + a * 3 * hw + q;
                    float c0 = cp[0], c1 = cp[hw], c2 = cp[2 * hw], r0 = tp[0] - c0, r1 = tp[hw] - c1, r2 = tp[2 * hw] - c2;
                    s[0] += r0 * w; s[1] += r1 * w; s[2] += r2 * w; s[3] += (r0 * c0 + r1 * c1 + r2 * c2) * w;
                    s[4] += w; s[5] += c0 * w; s[6] += c1 * w; s[7] += c2 * w; s[8] += (c0 * c0 + c1 * c1 + c2 * c2) * w;
                    s[9] += (r0 * r0 + r1 * r1 + r2 * r2) * w;
                }
                p += M;
                for (int k = 0; k < M; k++) p[k] = (float)s[k];
            }
            rowErr[y] = s[9];
        }
    }

    /// Sums of the maps under the shape. f: how much of the raster pixel a very thin shape really covers.
    bool Sums(ref Cand c, float* s, float* share, out float f)
    {
        f = 1;
        for (int k = 0; k < M - 1; k++) s[k] = 0;
        int type = b.Type[c.Kind];
        float rx = c.Rx / px, ry = c.Ry / px, cx = c.Cx / px, cy = c.Cy / px;
        if (type == Bank.Arc) return SumsArc(ref c, s, share);
        if (type == Bank.Line) ry *= b.LineT;
        const float thin = 0.7f;
        if (rx < thin) { f *= rx / thin; rx = thin; }
        if (ry < thin) { f *= ry / thin; ry = thin; }
        float co = (float)Math.Cos(c.Th), si = (float)Math.Sin(c.Th);
        float ey = type == Bank.Ellipse ? (float)Math.Sqrt(rx * rx * si * si + ry * ry * co * co) : Math.Abs(si) * rx + Math.Abs(co) * ry;
        int y0 = Math.Max(0, (int)Math.Ceiling(cy - ey - 0.5f)), y1 = Math.Min(res - 1, (int)Math.Floor(cy + ey - 0.5f));
        if (y0 > y1) return false;
        bool any = false;
        fixed (float* pp = P)
        for (int y = y0; y <= y1; y++)
        {
            float dy = y + 0.5f - cy, lo, hi;
            if (!Span(b, type, rx, ry, co, si, dy, out lo, out hi)) continue;
            lo += cx; hi += cx;
            if (lo < 0) lo = 0;
            if (hi > res) hi = res;
            if (hi <= lo) continue;
            int i0 = Math.Min((int)lo, res - 1), i1 = Math.Min((int)hi, res - 1); float a0 = lo - i0, a1 = hi - i1;
            float* row = pp + y * (res + 1) * M, p0 = row + i0 * M, p1 = row + i1 * M;
            for (int k = 0; k < M - 1; k++) s[k] += p1[k] + (p1[k + M] - p1[k]) * a1 - p0[k] - (p0[k + M] - p0[k]) * a0;
            if (share != null)
            {
                share[palN] += hi - lo;
                for (int k = 0; k < palN; k++)
                {
                    int q = (k * res + y) * (res + 1);
                    share[k] += PalPre[q + i1] + (PalPre[q + i1 + 1] - PalPre[q + i1]) * a1 - PalPre[q + i0] - (PalPre[q + i0 + 1] - PalPre[q + i0]) * a0;
                }
            }
            any = true;
        }
        return any;
    }

    /// Where the row dy (from the centre) crosses the shape: lo..hi. Lines come here as thin rectangles.
    public static bool Span(Bank b, int type, float rx, float ry, float co, float si, float dy, out float lo, out float hi)
    {
        lo = -1e9f; hi = 1e9f;
        if (type == Bank.Ellipse)
        {
            float ix = 1 / (rx * rx), iy = 1 / (ry * ry), A = co * co * ix + si * si * iy, B = dy * co * si * (ix - iy);
            float D = B * B - A * (dy * dy * (si * si * ix + co * co * iy) - 1);
            if (D <= 0) return false;
            D = (float)Math.Sqrt(D); lo = (-B - D) / A; hi = (-B + D) / A;
            return true;
        }
        if (type == Bank.Tri)
        {   // y' <= yb,  +-h x' - w (y' - ya) <= 0
            float ya = b.TriA * ry, yb = b.TriB * ry, h = yb - ya;
            return Half(-si, dy * co - yb, ref lo, ref hi) && Half(h * co + rx * si, h * dy * si - rx * (dy * co - ya), ref lo, ref hi)
                && Half(-h * co + rx * si, -h * dy * si - rx * (dy * co - ya), ref lo, ref hi);
        }
        return Half(co, dy * si - rx, ref lo, ref hi) && Half(-co, -dy * si - rx, ref lo, ref hi)
            && Half(-si, dy * co - ry, ref lo, ref hi) && Half(si, -dy * co - ry, ref lo, ref hi);
    }

    static bool Half(float k, float c, ref float lo, ref float hi)     // k * dx + c <= 0
    {
        if (Math.Abs(k) < 1e-6f) return c <= 0;
        float v = -c / k;
        if (k > 0) { if (v < hi) hi = v; } else if (v > lo) lo = v;
        return lo < hi;
    }

    bool SumsArc(ref Cand c, float* s, float* share)
    {
        var g = new Geo(b, c.Cx, c.Cy, c.Rx, c.Ry, c.Th, c.Kind);
        float x0, y0, x1, y1; bool any = false;
        g.Box(px, out x0, out y0, out x1, out y1);
        int iy0 = Math.Max(0, (int)(y0 / px)), iy1 = Math.Min(res - 1, (int)(y1 / px));
        fixed (float* pp = P)
        for (int y = iy0; y <= iy1; y++)
        {
            float dy = (y + 0.5f) * px - g.Cy, lo, hi;
            if (!g.Row(dy, px, out lo, out hi)) continue;
            int i0 = Math.Max(0, (int)((lo + g.Cx) / px)), i1 = Math.Min(res - 1, (int)((hi + g.Cx) / px));
            for (int x = i0; x <= i1; x++)
            {
                float dx = (x + 0.5f) * px - g.Cx, m = Sdf.Dist(b, ref g, dx * g.C + dy * g.S, -dx * g.S + dy * g.C) / px + 0.5f;
                if (m <= 0) continue;
                if (m > 1) m = 1;
                float* p = pp + (y * (res + 1) + x) * M;
                for (int k = 0; k < 4; k++) s[k] += m * (p[k + M] - p[k]);
                for (int k = 4; k < M - 1; k++) s[k] += m * m * (p[k + M] - p[k]);
                if (share != null)
                {
                    share[palN] += m;
                    for (int k = 0; k < palN; k++) { int q = (k * res + y) * (res + 1) + x; share[k] += m * (PalPre[q + 1] - PalPre[q]); }
                }
                any = true;
            }
        }
        return any;
    }

    void Rate(ref Cand c, float* s, float* share)
    {
        float f; c.Gain = -1e9f;
        if (palN > 0) for (int k = 0; k <= palN; k++) share[k] = 0;
        if (!Sums(ref c, s, palN > 0 ? share : null, out f)) return;
        bool line = b.IsLine[c.Kind];
        float B0 = s[4] + 1e-6f;
        if (palN > 0)
        {   // flat colours: opaque, the palette colour with the best gain that really fills the area
            for (int k = 0; k < palN; k++)
            {
                if ((line && !palDark[k]) || share[k] < 0.25f * share[palN]) continue;
                float r = Pal[k * 3], g = Pal[k * 3 + 1], e = Pal[k * 3 + 2];
                float gain = 2 * f * (r * s[0] + g * s[1] + e * s[2] - s[3])
                             - f * f * ((r * r + g * g + e * e) * B0 - 2 * (r * s[5] + g * s[6] + e * s[7]) + s[8]);
                if (gain > c.Gain) { c.Gain = gain; c.R = r; c.G = g; c.B = e; c.A = 1; }
            }
            return;
        }
        for (int k = 0; k < Opac.Length; k++)
        {
            float o = Opac[k] * f, d = 1 / (o * B0);
            float r = Clamp((s[0] + o * s[5]) * d), g = Clamp((s[1] + o * s[6]) * d), e = Clamp((s[2] + o * s[7]) * d);
            if (line) { float m = Math.Max(r, Math.Max(g, e)); if (m > b.MaxValue) { m = b.MaxValue / m; r *= m; g *= m; e *= m; } }
            float gain = 2 * o * (r * s[0] + g * s[1] + e * s[2] - s[3])
                         - o * o * ((r * r + g * g + e * e) * B0 - 2 * (r * s[5] + g * s[6] + e * s[7]) + s[8]);
            if (gain > c.Gain) { c.Gain = gain; c.R = r; c.G = g; c.B = e; c.A = Opac[k]; }
        }
    }

    static float Clamp(float v) { return v < 0 ? 0 : v > 1 ? 1 : v; }

    Cand Random(ref Rng g, double[] cum)
    {
        double t = g.U() * cum[res];
        int lo = 0, hi = res - 1;
        while (lo < hi) { int m = (lo + hi) / 2; if (cum[m + 1] <= t) lo = m + 1; else hi = m; }
        int y = lo; float v = (float)(t - cum[y]); int row = y * (res + 1);
        lo = 0; hi = res - 1;
        while (lo < hi) { int m = (lo + hi) / 2; if (P[(row + m + 1) * M + 9] <= v) lo = m + 1; else hi = m; }
        int x = lo, q = y * res + x;
        var c = new Cand();
        c.Cx = (x + g.U()) * px; c.Cy = (y + g.U()) * px;
        int fam = g.I(FamStart.Length - 1 > 0 ? FamStart.Length - 1 : 1);
        c.Kind = FamStart.Length > 1 ? Fams[FamStart[fam] + g.I(FamStart[fam + 1] - FamStart[fam])] : 0;
        if (g.U() < ellipseShare || (Low.Length > 0 && Low[q] != 0)) c.Kind = 0;
        if (b.IsLine[c.Kind] && (lines >= maxLines || (NoLine.Length > 0 && NoLine[q] != 0))) c.Kind = 0;
        float r = canvas * (float)Math.Exp(Lerp(-5.5215f, -1.3863f, g.U())), asp = (float)Math.Exp((g.U() * 2 - 1) * 0.9f);
        c.Rx = r * asp; c.Ry = r / asp; c.Th = g.U() * 6.2831853f;
        if (b.IsLine[c.Kind])
        {
            float thick = (float)Math.Exp(Lerp(0.4055f, 2.6391f, g.U())), len = (float)Math.Exp(Lerp(2.3026f, 5.7038f, g.U()));
            c.Rx = len / 2; c.Ry = Math.Min(thick / (2 * b.LineT), b.RyCap(c.Rx));
            if (Outline.Length > 0 && g.U() < 0.75f)
            {
                int k = g.I(Outline.Length / 3) * 3;
                c.Cx = Outline[k]; c.Cy = Outline[k + 1]; c.Th = Outline[k + 2];
            }
        }
        return c;
    }

    static float Lerp(float a, float b, float t) { return a + (b - a) * t; }

    void Paint(ref Cand c)
    {
        var g = new Geo(b, c.Cx, c.Cy, c.Rx, c.Ry, c.Th, c.Kind);
        float soft = 0.5f * px, m = Sdf.Edge * soft, x0, y0, x1, y1;
        g.Box(m, out x0, out y0, out x1, out y1);
        int hw = res * res;
        for (int y = Math.Max(0, (int)(y0 / px)); y <= Math.Min(res - 1, (int)(y1 / px)); y++)
        {
            float dy = (y + 0.5f) * px - g.Cy, lo, hi;
            if (!g.Row(dy, m, out lo, out hi)) continue;
            int i0 = Math.Max(0, (int)((lo + g.Cx) / px)), i1 = Math.Min(res - 1, (int)((hi + g.Cx) / px));
            for (int x = i0; x <= i1; x++)
            {
                float dx = (x + 0.5f) * px - g.Cx, t = Sdf.Dist(b, ref g, dx * g.C + dy * g.S, -dx * g.S + dy * g.C) / soft;
                if (t <= -Sdf.Edge) continue;
                float a = c.A * (t >= Sdf.Edge ? 1 : Sdf.Sig(t));
                for (int k = 0; k < pairs; k++)
                {
                    int q = k * 3 * hw + y * res + x;
                    C[q] += a * (c.R - C[q]); C[q + hw] += a * (c.G - C[q + hw]); C[q + 2 * hw] += a * (c.B - C[q + 2 * hw]);
                }
            }
            if (i0 <= i1) Refresh(y, i0);
        }
    }

    public Dictionary<string, Array> Run()
    {
        var done = new List<Cand>(n);
        var best = new Cand[islands]; var cum = new double[res + 1];
        var sw = Stopwatch.StartNew(); int nextLog = 200;
        for (int step = 0; done.Count < n; step++)
        {
            for (int y = 0; y < res; y++) cum[y + 1] = cum[y] + rowErr[y];
            int st = step;
            Parallel.For(0, islands, po, i =>
            {
                float* s = stackalloc float[M]; float* sh = stackalloc float[palN + 1];
                var g = new Rng((ulong)(seed * 7919 + 1) * 1000003UL + (ulong)st * 4099UL + (ulong)i);
                var top = new Cand { Gain = -1e9f };
                for (int k = 0; k < tries; k++) { var c = Random(ref g, cum); Rate(ref c, s, sh); if (c.Gain > top.Gain) top = c; }
                float sc = 1; int miss = 0;
                for (int k = 0; k < climb; k++)
                {
                    var c = top; float ry = b.IsLine[c.Kind] ? c.Ry * b.LineT : c.Ry;
                    switch (g.I(4))       // one or two properties at a time: more mutations succeed
                    {
                        case 0: c.Cx += g.N() * c.Rx * 0.3f * sc; c.Cy += g.N() * Math.Max(ry, 1) * 0.3f * sc; break;
                        case 1: c.Rx *= (float)Math.Exp(g.N() * 0.3f * sc); c.Ry *= (float)Math.Exp(g.N() * 0.3f * sc); break;
                        case 2: c.Th += g.N() * 0.35f * sc; break;
                        default:          // stretch in one direction, the opposite side stays where it is
                            float e = c.Rx * g.N() * 0.25f * sc, h = ry * g.N() * 0.25f * sc, co = (float)Math.Cos(c.Th), si = (float)Math.Sin(c.Th);
                            bool ax = g.U() < 0.5f; float sg = g.U() < 0.5f ? -1 : 1;
                            if (ax) { c.Rx = Math.Abs(c.Rx + e); c.Cx += sg * e * co; c.Cy += sg * e * si; }
                            else { c.Ry = Math.Abs(ry + h) / (b.IsLine[c.Kind] ? b.LineT : 1); c.Cx -= sg * h * si; c.Cy += sg * h * co; }
                            break;
                    }
                    if (c.Rx < 0.8f) c.Rx = 0.8f;
                    if (c.Ry < 0.8f) c.Ry = 0.8f;
                    if (b.IsLine[c.Kind]) c.Ry = Math.Min(c.Ry, b.RyCap(c.Rx));
                    Rate(ref c, s, sh);
                    if (c.Gain > top.Gain) { top = c; miss = 0; }
                    else if (++miss >= 10) { miss = 0; sc *= 0.75f; }
                }
                best[i] = top;
            });
            Array.Sort(best, (p, q) => q.Gain.CompareTo(p.Gain));
            int first = done.Count;
            for (int i = 0; i < islands && done.Count < n && done.Count - first < perStep; i++)
            {
                var c = best[i]; bool ok = i == 0 || (c.Gain > 0 && c.Gain > 0.3f * best[0].Gain);
                for (int k = first; k < done.Count && ok; k++)       // independent winners only: their gains stay exact
                {
                    float dx = c.Cx - done[k].Cx, dy = c.Cy - done[k].Cy, r = Math.Max(c.Rx, c.Ry) + Math.Max(done[k].Rx, done[k].Ry) + 2 * px;
                    ok = dx * dx + dy * dy > r * r;
                }
                if (!ok) continue;
                done.Add(c); Paint(ref c);
                if (b.IsLine[c.Kind]) lines++;
            }
            if (done.Count >= nextLog)
            {
                nextLog += 200;
                double e = 0; for (int y = 0; y < res; y++) e += rowErr[y];
                Program.Say(string.Format("  greedy {0}/{1}  weighted PSNR {2:0.00} dB  [{3:0}s]", done.Count, n,
                    10 * Math.Log10(pairs * 3.0 * res * res / Math.Max(e, 1e-9)), sw.Elapsed.TotalSeconds));
            }
        }
        var o = new Dictionary<string, Array>();
        o["cx"] = done.ConvertAll(c => c.Cx).ToArray(); o["cy"] = done.ConvertAll(c => c.Cy).ToArray();
        o["rx"] = done.ConvertAll(c => c.Rx).ToArray(); o["ry"] = done.ConvertAll(c => c.Ry).ToArray();
        o["th"] = done.ConvertAll(c => c.Th).ToArray(); o["a"] = done.ConvertAll(c => c.A).ToArray();
        o["kind"] = done.ConvertAll(c => c.Kind).ToArray();
        var col = new float[done.Count * 3];
        for (int i = 0; i < done.Count; i++) { col[i * 3] = done[i].R; col[i * 3 + 1] = done[i].G; col[i * 3 + 2] = done[i].B; }
        o["col"] = col;
        return o;
    }
}

// ------------------------------------------------------------------------------------------------ placing masks

/// Masks one by one: each covers as much of the "good" map (what should be erased) and as little of "bad" as possible.
sealed unsafe class Masks
{
    struct Cand { public float Cx, Cy, Rx, Ry, Th, Gain; public int Kind; }
    readonly Bank b; readonly ParallelOptions po; readonly int res, n, islands, tries, climb, seed; readonly float px, canvas, minGain, minSize;
    readonly float[] good, bad, box; readonly int[] kinds; readonly double[] P;

    public Masks(Dictionary<string, Array> d, ParallelOptions po)
    {
        this.po = po; b = new Bank(d); var i = (int[])d["ints"]; var f = (float[])d["floats"];
        res = i[0]; n = i[1]; islands = i[2]; tries = i[3]; climb = i[4]; seed = i[5];
        canvas = f[0]; minGain = f[1]; minSize = f[2]; px = canvas / res;
        good = (float[])d["good"]; bad = (float[])d["bad"]; kinds = (int[])d["kinds"]; box = (float[])d["mask_box"]; P = new double[res * (res + 1)];
    }

    void Rate(ref Cand c)
    {
        MaskBox.Fit(box, c.Th, ref c.Cx, ref c.Cy, ref c.Rx, ref c.Ry);
        float rx = c.Rx / px, ry = c.Ry / px, cx = c.Cx / px, cy = c.Cy / px, co = (float)Math.Cos(c.Th), si = (float)Math.Sin(c.Th);
        int type = b.Type[c.Kind];
        float ey = Math.Abs(si) * rx + Math.Abs(co) * ry; double s = 0;
        for (int y = Math.Max(0, (int)(cy - ey - 0.5f)); y <= Math.Min(res - 1, (int)(cy + ey)); y++)
        {
            float lo, hi;
            if (!Greedy.Span(b, type, rx, ry, co, si, y + 0.5f - cy, out lo, out hi)) continue;
            lo = Math.Max(0, lo + cx); hi = Math.Min(res, hi + cx);
            if (hi <= lo) continue;
            int i0 = Math.Min((int)lo, res - 1), i1 = Math.Min((int)hi, res - 1), q = y * (res + 1);
            s += P[q + i1] + (P[q + i1 + 1] - P[q + i1]) * (hi - i1) - P[q + i0] - (P[q + i0 + 1] - P[q + i0]) * (lo - i0);
        }
        c.Gain = (float)s;
    }

    public Dictionary<string, Array> Run()
    {
        var done = new List<Cand>(); var best = new Cand[islands]; var cum = new double[res * res + 1];
        for (int step = 0; step < n; step++)
        {
            for (int y = 0; y < res; y++) for (int x = 0; x < res; x++)
            {
                int q = y * res + x; cum[q + 1] = cum[q] + good[q];
                P[y * (res + 1) + x + 1] = P[y * (res + 1) + x] + good[q] - bad[q];
            }
            if (cum[res * res] < 1e-3) break;
            int st = step;
            Parallel.For(0, islands, po, i =>
            {
                var g = new Rng((ulong)(seed + 11) * 1000003UL + (ulong)st * 4099UL + (ulong)i); var top = new Cand { Gain = -1e30f };
                for (int k = 0; k < tries; k++)
                {
                    double v = g.U() * cum[res * res]; int lo = 0, hi = res * res - 1;
                    while (lo < hi) { int m = (lo + hi) / 2; if (cum[m + 1] <= v) lo = m + 1; else hi = m; }
                    float r = canvas * (float)Math.Exp(Math.Log(minSize) + g.U() * (Math.Log(0.35) - Math.Log(minSize))), asp = (float)Math.Exp((g.U() * 2 - 1));
                    var c = new Cand { Cx = (lo % res + g.U()) * px, Cy = (lo / res + g.U()) * px, Rx = r * asp, Ry = r / asp, Th = g.U() * 6.2831853f, Kind = kinds[g.I(kinds.Length)] };
                    Rate(ref c); if (c.Gain > top.Gain) top = c;
                }
                float sc = 1; int miss = 0;
                for (int k = 0; k < climb; k++)
                {
                    var c = top;
                    switch (g.I(3))
                    {
                        case 0: c.Cx += g.N() * c.Rx * 0.3f * sc; c.Cy += g.N() * c.Ry * 0.3f * sc; break;
                        case 1: c.Rx = Math.Max(2, c.Rx * (float)Math.Exp(g.N() * 0.3f * sc)); c.Ry = Math.Max(2, c.Ry * (float)Math.Exp(g.N() * 0.3f * sc)); break;
                        default: c.Th += g.N() * 0.3f * sc; break;
                    }
                    Rate(ref c);
                    if (c.Gain > top.Gain) { top = c; miss = 0; } else if (++miss >= 10) { miss = 0; sc *= 0.75f; }
                }
                best[i] = top;
            });
            var w = best[0];
            foreach (var c in best) if (c.Gain > w.Gain) w = c;
            if (w.Gain <= minGain) break;
            done.Add(w);
            var o = new Geo(b, w.Cx, w.Cy, w.Rx, w.Ry, w.Th, w.Kind); float soft = 0.5f * px;
            for (int y = 0; y < res; y++) for (int x = 0; x < res; x++)
            {
                float dx = (x + 0.5f) * px - o.Cx, dy = (y + 0.5f) * px - o.Cy, t = Sdf.Dist(b, ref o, dx * o.C + dy * o.S, -dx * o.S + dy * o.C) / soft;
                if (t <= -Sdf.Edge) continue;
                float keep = t >= Sdf.Edge ? 0 : 1 - Sdf.Sig(t);
                good[y * res + x] *= keep; bad[y * res + x] *= keep;
            }
        }
        var r2 = new Dictionary<string, Array>();
        r2["cx"] = done.ConvertAll(c => c.Cx).ToArray(); r2["cy"] = done.ConvertAll(c => c.Cy).ToArray();
        r2["rx"] = done.ConvertAll(c => c.Rx).ToArray(); r2["ry"] = done.ConvertAll(c => c.Ry).ToArray();
        r2["th"] = done.ConvertAll(c => c.Th).ToArray(); r2["kind"] = done.ConvertAll(c => c.Kind).ToArray();
        r2["good"] = good;
        return r2;
    }
}

// ------------------------------------------------------------------------------------------------ drawing

/// The finished stack over nothing: premultiplied colour + transmittance (1 = untouched).
static class Render
{
    public static Dictionary<string, Array> Run(Dictionary<string, Array> d, ParallelOptions po)
    {
        var b = new Bank(d); var i = (int[])d["ints"]; var f = (float[])d["floats"];
        int H = i[0], W = i[1], n = i[2]; float X0 = f[0], Y0 = f[1], px = f[2], py = f[3], sp = f[4] * px;
        var P = new float[3 * H * W]; var T = new float[H * W];
        Draw(b, po, H, W, n, X0, Y0, px, py, sp, (float[])d["params"], (int[])d["kind"], (int[])d["mask"], P, T);
        return new Dictionary<string, Array> { { "rgb", P }, { "tr", T } };
    }

    public static void Draw(Bank b, ParallelOptions po, int H, int W, int n, float X0, float Y0, float px, float py, float sp,
                            float[] p, int[] kind, int[] mask, float[] P, float[] T)
    {
        float mar = Sdf.Edge * sp; var geo = new Geo[n]; var top = new float[n]; var bot = new float[n];
        for (int k = 0; k < n; k++)
        {
            float x0, x1; geo[k] = new Geo(b, p[k * 9], p[k * 9 + 1], p[k * 9 + 2], p[k * 9 + 3], p[k * 9 + 4], kind[k]);
            geo[k].Box(mar, out x0, out top[k], out x1, out bot[k]);
        }
        Parallel.For(0, H, po, y =>
        {
            int row = y * W; float cy = Y0 + (y + 0.5f) * py;
            for (int x = 0; x < W; x++) T[row + x] = 1;
            for (int k = 0; k < n; k++)
            {
                if (cy < top[k] || cy > bot[k]) continue;
                var g = geo[k]; float dy = cy - g.Cy, lo, hi;
                if (!g.Row(dy, mar, out lo, out hi)) continue;
                float r = p[k * 9 + 5], gg = p[k * 9 + 6], bb = p[k * 9 + 7], al = p[k * 9 + 8], o = g.Cx - X0;
                int i0 = Math.Max(0, (int)Math.Ceiling((lo + o) / px - 0.5f)), i1 = Math.Min(W - 1, (int)Math.Floor((hi + o) / px - 0.5f));
                for (int x = i0; x <= i1; x++)
                {
                    float dx = X0 + (x + 0.5f) * px - g.Cx, t = Sdf.Dist(b, ref g, dx * g.C + dy * g.S, -dx * g.S + dy * g.C) / sp;
                    if (t <= -Sdf.Edge) continue;
                    float a = Math.Min(0.9999f, (t >= Sdf.Edge ? 1 : Sdf.Sig(t)) * al), c = 1 - a; int q = row + x;
                    if (mask[k] != 0) { P[q] *= c; P[q + H * W] *= c; P[q + 2 * H * W] *= c; T[q] = 1 - (1 - T[q]) * c; }
                    else { P[q] = P[q] * c + a * r; P[q + H * W] = P[q + H * W] * c + a * gg; P[q + 2 * H * W] = P[q + 2 * H * W] * c + a * bb; T[q] *= c; }
                }
            }
        });
    }
}

/// Pictures of the unfinished work for the window: int32 width, height, layers shown so far (0 = all), then RGBA bytes
/// (colour already multiplied by alpha). The file is replaced as a whole; if the window is reading it, the frame is skipped.
static class Live
{
    const int Size = 768;
    static string path; static Stopwatch clock = Stopwatch.StartNew(); static long last = -1000000;
    static float[] over, P, T; static int[] overKind, overMask;     // finished layers on top of the ones being polished

    public static bool Due(int ms) { return path != null && clock.ElapsedMilliseconds - last >= ms; }

    public static void Init(string file, Dictionary<string, Array> d)
    {
        path = file; P = new float[3 * Size * Size]; T = new float[Size * Size];
        over = (float[])d["over"]; overKind = (int[])d["over_kind"]; overMask = (int[])d["over_mask"];
    }

    static A[] Join<A>(A[] a, A[] b)
    {
        var r = new A[a.Length + b.Length];
        a.CopyTo(r, 0); b.CopyTo(r, a.Length);
        return r;
    }

    public static void Frame(Bank b, ParallelOptions po, float canvas, float[] p, int[] kind, int[] mask, int shown)
    {
        float px = canvas / Size; int hw = Size * Size;
        var k = Join(kind, overKind);
        Array.Clear(P, 0, P.Length);
        Render.Draw(b, po, Size, Size, shown > 0 ? shown : k.Length, 0, 0, px, px, 0.5f * px, Join(p, over), k, Join(mask, overMask), P, T);
        var o = new byte[12 + hw * 4];
        Buffer.BlockCopy(new[] { Size, Size, shown }, 0, o, 0, 12);
        for (int i = 0; i < hw; i++)
        {
            float a = Math.Min(1, Math.Max(0, 1 - T[i]));
            for (int c = 0; c < 3; c++) o[12 + i * 4 + c] = (byte)(Math.Min(a, Math.Max(0, P[c * hw + i])) * 255 + 0.5f);
            o[12 + i * 4 + 3] = (byte)(a * 255 + 0.5f);
        }
        try
        {
            File.WriteAllBytes(path + ".tmp", o);
            if (File.Exists(path)) File.Replace(path + ".tmp", path, null); else File.Move(path + ".tmp", path);
        }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
        last = clock.ElapsedMilliseconds;
    }
}

// ------------------------------------------------------------------------------------------------ polishing

/// All layers at once: gradient descent (Adam) on position, size, rotation, colour and opacity.
sealed unsafe class Joint
{
    const int Tile = 32, NP = 9;            // parameters per layer: cx cy lrx lry th r g b al
    sealed class View { public int H, W; public float X0, Y0, Px, Py, K; public float[] T, Wt; }     // the picture or a zone close-up
    sealed class Work { public Geo[] G; public float[] Al = new float[0]; public double[] Gr; public int[] Px = new int[0]; public double Loss; public int[] Off; }

    readonly Bank b; readonly ParallelOptions po;
    readonly int n, nm, at, iters; readonly bool fixedColour;
    readonly float lr, canvas, aMin, aMax; readonly string tag; readonly bool quiet;
    readonly float[] p, box; readonly int[] kind; readonly List<View> views = new List<View>();

    public Joint(Dictionary<string, Array> d, ParallelOptions po)
    {
        this.po = po; b = new Bank(d);
        var i = (int[])d["ints"]; var f = (float[])d["floats"];
        n = i[0]; nm = i[1]; at = i[2]; iters = i[3]; fixedColour = i[4] != 0; quiet = i[5] != 0; tag = "#" + (char)i[6];
        canvas = f[0]; lr = f[1]; aMin = f[2]; aMax = f[3];
        box = (float[])d["mask_box"];
        p = (float[])d["params"]; kind = (int[])d["kind"];     // painting order: base layers, masks (nm from `at`), the rest
        for (int k = 0; d.ContainsKey("view" + k); k++)
        {
            var v = (float[])d["view" + k];                    // h, w, x0, y0, x1, y1, share of the loss
            var o = new View { H = (int)v[0], W = (int)v[1], X0 = v[2], Y0 = v[3], T = (float[])d["target" + k], Wt = (float[])d["weight" + k] };
            o.Px = (v[4] - v[2]) / o.W; o.Py = (v[5] - v[3]) / o.H; o.K = v[6] * 0.5f / 3 / (o.H * o.W);
            views.Add(o);
        }
    }

    static float Sig(float v) { return (float)(1 / (1 + Math.Exp(-v))); }

    /// Runs body(0..count-1) on all threads, each takes the next index as soon as it is free (Parallel.For hands them out in
    /// growing portions: at the end most threads wait for the one that got the heavy tiles).
    void Each(int count, Action<int> body)
    {
        int next = 0;
        Parallel.For(0, Math.Min(count, po.MaxDegreeOfParallelism), po, _ =>
        {
            for (int i = Interlocked.Increment(ref next) - 1; i < count; i = Interlocked.Increment(ref next) - 1) body(i);
        });
    }

    public Dictionary<string, Array> Run()
    {
        int all = n + nm, len = all * NP; bool first = tag == "#1";
        var m = new float[len]; var s = new float[len]; var g = new double[len];
        var geo = new Geo[all]; var col = new float[all * 4];
        var pool = new List<Work>(); var idle = new Stack<Work>(); var sw = Stopwatch.StartNew();
        var jobs = new List<int[]>();
        for (int v = 0; v < views.Count; v++)
            for (int y = 0; y < views[v].H; y += Tile) for (int x = 0; x < views[v].W; x += Tile) jobs.Add(new[] { v, y, x });
        var lists = new List<int>[jobs.Count];
        for (int j = 0; j < lists.Length; j++) lists[j] = new List<int>();
        const int Part = 64;           // layers per portion of the per-layer work
        int parts = (all + Part - 1) / Part;
        Action<int> prepare = i =>
        {
            int q = i * NP;
            geo[i] = new Geo(b, p[q], p[q + 1], (float)Math.Exp(p[q + 2]), (float)Math.Exp(p[q + 3]), p[q + 4], kind[i]);
            for (int k = 0; k < 3; k++) col[i * 4 + k] = fixedColour ? p[q + 5 + k] : Sig(p[q + 5 + k]);
            col[i * 4 + 3] = IsMask(i) ? 1 : fixedColour ? p[q + 8] : aMin + (aMax - aMin) * Sig(p[q + 8]);
        };
        for (int i = 0; i < all; i++) prepare(i);
        var order = new int[jobs.Count]; var cost = new int[jobs.Count];
        for (int it = 0; it < iters; it++)
        {
            float prog = it / (float)Math.Max(iters - 1, 1), soft = 1 - 0.6f * prog;
            Bin(geo, lists, soft);
            for (int j = 0; j < order.Length; j++) { order[j] = j; cost[j] = -lists[j].Count; }
            Array.Sort(cost, order);                       // the heaviest tiles first
            pool.Clear(); int next = 0;
            Parallel.For(0, Math.Min(order.Length, po.MaxDegreeOfParallelism), po, _ =>
            {
                int k = Interlocked.Increment(ref next) - 1;
                if (k >= order.Length) return;
                Work w = null;
                lock (idle) if (idle.Count > 0) w = idle.Pop();
                if (w == null) w = new Work { Gr = new double[len], G = geo }; else { Array.Clear(w.Gr, 0, len); w.Loss = 0; }
                for (; k < order.Length; k = Interlocked.Increment(ref next) - 1)
                {
                    int j = order[k];
                    TileStep(views[jobs[j][0]], jobs[j][1], jobs[j][2], lists[j], soft, col, w);
                }
                lock (pool) pool.Add(w);
            });
            double loss = 0;
            foreach (var w in pool) { idle.Push(w); loss += w.Loss; }
            // Adam with a cosine schedule
            float sch = 0.5f * (1 + (float)Math.Cos(Math.PI * it / iters)) * lr;
            double c1 = 1 - Math.Pow(0.9, it + 1), c2 = 1 - Math.Pow(0.99, it + 1);
            Each(parts, part =>
            {
                int from = part * Part, to = Math.Min(all, from + Part);
                Array.Clear(g, from * NP, (to - from) * NP);
                foreach (var w in pool) { var gr = w.Gr; for (int i = from * NP; i < to * NP; i++) g[i] += gr[i]; }
                for (int l = from; l < to; l++)
                {
                    int count = fixedColour || IsMask(l) ? 5 : NP;
                    for (int k = 0; k < count; k++)
                    {
                        int i = l * NP + k;
                        float e = (float)g[i], rate = k < 2 ? sch * canvas / 1400 : k < 5 ? 0.01f * sch : 0.03f * sch;
                        m[i] = 0.9f * m[i] + 0.1f * e; s[i] = 0.99f * s[i] + 0.01f * e * e;
                        p[i] -= (float)(rate * (m[i] / c1) / (Math.Sqrt(s[i] / c2) + 1e-8));
                    }
                    Limit(l);
                    prepare(l);
                }
            });
            // placing takes a moment, polishing takes a while: during its first part the layers appear one after another
            float seen = first ? Math.Min(1, prog / 0.6f) : 1;
            if (!quiet && Live.Due(seen < 1 ? 250 : 1000))
            {
                var lp = new float[len]; var lm = new int[all];
                for (int i = 0; i < all; i++)
                {
                    int q = i * NP; lm[i] = IsMask(i) ? 1 : 0;
                    lp[q] = p[q]; lp[q + 1] = p[q + 1]; lp[q + 2] = (float)Math.Exp(p[q + 2]); lp[q + 3] = (float)Math.Exp(p[q + 3]); lp[q + 4] = p[q + 4];
                    for (int k = 0; k < 3; k++) lp[q + 5 + k] = fixedColour ? p[q + 5 + k] : Sig(p[q + 5 + k]);
                    lp[q + 8] = IsMask(i) ? 1 : fixedColour ? p[q + 8] : aMin + (aMax - aMin) * Sig(p[q + 8]);
                }
                Live.Frame(b, po, canvas, lp, kind, lm, seen < 1 ? Math.Max(1, (int)(all * seen * seen)) : 0);
            }
            if (!quiet && (it % 100 == 0 || it == iters - 1))
                Program.Say(string.Format("  joint{0} {1,4}/{2}  loss {3:0.000000}  [{4:0}s]", tag, it, iters, loss, sw.Elapsed.TotalSeconds));
        }
        return new Dictionary<string, Array> { { "params", p } };
    }

    bool IsMask(int i) { return i >= at && i < at + nm; }

    /// Keeps layer i within its bounds.
    void Limit(int i)
    {
        int q = i * NP; float lo = IsMask(i) ? 0.6931472f : 0;
        if (p[q + 2] < lo) p[q + 2] = lo;
        if (p[q + 3] < lo) p[q + 3] = lo;
        if (IsMask(i))
        {
            float rx = (float)Math.Exp(p[q + 2]), ry = (float)Math.Exp(p[q + 3]), was = rx, was2 = ry;
            MaskBox.Fit(box, p[q + 4], ref p[q], ref p[q + 1], ref rx, ref ry);
            if (rx != was) p[q + 2] = (float)Math.Log(rx);
            if (ry != was2) p[q + 3] = (float)Math.Log(ry);
            return;
        }
        if (!b.IsLine[kind[i]]) return;
        p[q + 3] = Math.Min(p[q + 3], (float)Math.Log(b.RyCap((float)Math.Exp(p[q + 2]))));      // a line stays a line
        if (fixedColour) return;
        float r = Sig(p[q + 5]), g = Sig(p[q + 6]), e = Sig(p[q + 7]), top = Math.Max(r, Math.Max(g, e));
        if (top <= b.MaxValue) return;                                                          // and stays dark
        p[q + 5] = Logit(r * b.MaxValue / top); p[q + 6] = Logit(g * b.MaxValue / top); p[q + 7] = Logit(e * b.MaxValue / top);
    }

    static float Logit(float v) { v = Math.Min(0.998f, Math.Max(0.002f, v)); return (float)Math.Log(v / (1 - v)); }

    /// Which layers touch which tile (in painting order).
    void Bin(Geo[] geo, List<int>[] lists, float soft)
    {
        foreach (var l in lists) l.Clear();
        int start = 0;
        foreach (var v in views)
        {
            int tw = (v.W + Tile - 1) / Tile, th = (v.H + Tile - 1) / Tile;
            float mar = Sdf.Edge * soft * v.Px;
            for (int i = 0; i < geo.Length; i++)
            {
                float x0, y0, x1, y1; geo[i].Box(mar, out x0, out y0, out x1, out y1);
                int a0 = Math.Max(0, (int)Math.Floor((x0 - v.X0) / v.Px / Tile)), a1 = Math.Min(tw - 1, (int)Math.Floor((x1 - v.X0) / v.Px / Tile));
                int b0 = Math.Max(0, (int)Math.Floor((y0 - v.Y0) / v.Py / Tile)), b1 = Math.Min(th - 1, (int)Math.Floor((y1 - v.Y0) / v.Py / Tile));
                for (int y = b0; y <= b1; y++) for (int x = a0; x <= a1; x++) lists[start + y * tw + x].Add(i);
            }
            start += tw * th;
        }
    }

    /// Nothing in the tile counts (the inside of the frame view).
    static bool Empty(View v, int ty, int tx, int h, int w)
    {
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) if (v.Wt[(ty + y) * v.W + tx + x] != 0) return false;
        return true;
    }

    void TileStep(View v, int ty, int tx, List<int> ids, float soft, float[] col, Work wk)
    {
        int h = Math.Min(Tile, v.H - ty), w = Math.Min(Tile, v.W - tx), hw = v.H * v.W, need = ids.Count * Tile * Tile;
        if (Empty(v, ty, tx, h, w)) return;
        if (wk.Px.Length < need) { wk.Px = new int[need * 3 / 2]; wk.Al = new float[need * 3 / 2 * 7]; }
        if (wk.Off == null || wk.Off.Length < ids.Count + 1) wk.Off = new int[ids.Count * 2 + 16];
        float* c = stackalloc float[Tile * Tile * 4];     // premultiplied r g b, transmittance
        float* a = stackalloc float[Tile * Tile * 4];     // adjoints
        for (int i = 0; i < Tile * Tile; i++) { c[i * 4] = c[i * 4 + 1] = c[i * 4 + 2] = 0; c[i * 4 + 3] = 1; }
        float sp = soft * v.Px, isp = 1 / sp, mar = Sdf.Edge * sp;
        int cnt = 0; double lossSum = 0;       // summed here: the workers' own counters share cache lines
        fixed (int* pix = wk.Px) fixed (float* st = wk.Al) fixed (Geo* gp = wk.G) fixed (float* cp = col) fixed (double* gr = wk.Gr)
        fixed (float* tt = v.T, ww = v.Wt)
        {
            // forward: composite bottom -> top, remember what was below (st: coverage, local x, local y, below r g b t)
            for (int l = 0; l < ids.Count; l++)
            {
                int id = ids[l]; wk.Off[l] = cnt;
                Geo* g = gp + id; float al = cp[id * 4 + 3], r = cp[id * 4], gg = cp[id * 4 + 1], bb = cp[id * 4 + 2]; bool mask = IsMask(id);
                for (int y = 0; y < h; y++)
                {
                    float dy = v.Y0 + (ty + y + 0.5f) * v.Py - g->Cy, lo, hi;
                    if (!g->Row(dy, mar, out lo, out hi)) continue;
                    float o = g->Cx - v.X0;
                    int i0 = Math.Max(0, (int)Math.Ceiling((lo + o) / v.Px - 0.5f) - tx), i1 = Math.Min(w - 1, (int)Math.Floor((hi + o) / v.Px - 0.5f) - tx);
                    for (int x = i0; x <= i1; x++)
                    {
                        float dx = v.X0 + (tx + x + 0.5f) * v.Px - g->Cx, lx = dx * g->C + dy * g->S, ly = -dx * g->S + dy * g->C;
                        float t = Sdf.Dist(b, ref *g, lx, ly) * isp;
                        if (t <= -Sdf.Edge) continue;
                        float cov = t >= Sdf.Edge ? 1 : Sdf.Sig(t), e = cov * al;
                        if (e > 0.9999f) e = 0.9999f;
                        int q = y * Tile + x; float* cc = c + q * 4; float* s = st + cnt * 7;
                        pix[cnt++] = q; s[0] = cov; s[1] = lx; s[2] = ly; s[3] = cc[0]; s[4] = cc[1]; s[5] = cc[2]; s[6] = cc[3];
                        float k = 1 - e;
                        if (mask) { cc[0] *= k; cc[1] *= k; cc[2] *= k; cc[3] = 1 - (1 - cc[3]) * k; }
                        else { cc[0] = cc[0] * k + e * r; cc[1] = cc[1] * k + e * gg; cc[2] = cc[2] * k + e * bb; cc[3] *= k; }
                    }
                }
            }
            wk.Off[ids.Count] = cnt;
            // error over a black and a white backdrop
            for (int y = 0; y < h; y++) for (int x = 0; x < w; x++)
            {
                int q = y * Tile + x, f = (ty + y) * v.W + tx + x; float* cc = c + q * 4; float* ad = a + q * 4;
                float k = v.K * ww[f], tr = cc[3] - (1 - tt[f + 3 * hw]), sum = 0, sl = 0;
                for (int i = 0; i < 3; i++)
                {
                    float eb = cc[i] - tt[f + i * hw], ew = eb + tr;
                    ad[i] = 2 * k * (eb + ew); sum += ew; sl += eb * eb + ew * ew;
                }
                ad[3] = 2 * k * sum; lossSum += k * sl;
            }
            wk.Loss += lossSum;
            // backward: top -> bottom
            for (int l = ids.Count - 1; l >= 0; l--)
            {
                int id = ids[l]; Geo* g = gp + id; float al = cp[id * 4 + 3], r = cp[id * 4], gg = cp[id * 4 + 1], bb = cp[id * 4 + 2]; bool mask = IsMask(id);
                double g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0, g5 = 0, g6 = 0, g7 = 0, g8 = 0; Grad d;
                for (int i = wk.Off[l]; i < wk.Off[l + 1]; i++)
                {
                    float* s = st + i * 7; float* ad = a + pix[i] * 4;
                    float cov = s[0], e = cov * al, ga; bool sat = e > 0.9999f;
                    if (sat) e = 0.9999f;
                    float k = 1 - e;
                    if (mask) ga = -(ad[0] * s[3] + ad[1] * s[4] + ad[2] * s[5]) + ad[3] * (1 - s[6]);
                    else
                    {
                        ga = ad[0] * (r - s[3]) + ad[1] * (gg - s[4]) + ad[2] * (bb - s[5]) - ad[3] * s[6];
                        g5 += ad[0] * e; g6 += ad[1] * e; g7 += ad[2] * e;
                    }
                    ad[0] *= k; ad[1] *= k; ad[2] *= k; ad[3] *= k;
                    if (sat) continue;
                    g8 += ga * cov;
                    if (cov >= 0.998f || cov <= 0.002f) continue;                 // flat part: the edge doesn't move here
                    Sdf.Full(b, ref *g, s[1], s[2], out d);
                    float z = ga * al * cov * (1 - cov) * isp, zx = z * d.X, zy = z * d.Y;
                    g0 += -zx * g->C + zy * g->S; g1 += -zx * g->S - zy * g->C;
                    g2 += z * d.Rx * g->Rx; g3 += z * d.Ry * g->Ry; g4 += zx * s[2] - zy * s[1];
                }
                double* o = gr + id * NP;
                o[0] += g0; o[1] += g1; o[2] += g2; o[3] += g3; o[4] += g4;
                if (mask) continue;
                o[5] += g5 * r * (1 - r); o[6] += g6 * gg * (1 - gg); o[7] += g7 * bb * (1 - bb);
                o[8] += g8 * (al - aMin) * (aMax - al) / (aMax - aMin);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ pruning

/// Port of livery_optimizer.optimize: drop the layers whose removal hurts least, re-fit the colours of the others.
sealed unsafe class Prune
{
    sealed class Lay { public int Id, Y0, X0, H, W; public float[] A, L, T; public float R, G, B; public double Cost; }

    readonly ParallelOptions po; readonly int S, keep; readonly bool refit; readonly float frac;
    readonly float[] bg, refr, wm; readonly List<Lay> ls = new List<Lay>();

    public Prune(Dictionary<string, Array> d, ParallelOptions po)
    {
        this.po = po; var b = new Bank(d); var i = (int[])d["ints"]; var f = (float[])d["floats"];
        S = i[0]; int n = i[1]; keep = i[2]; refit = i[3] != 0; frac = f[1];
        bg = (float[])d["bg"]; refr = (float[])d["target"]; wm = (float[])d["weight"];
        var p = (float[])d["params"]; var kind = (int[])d["kind"];       // cx cy rx ry th r g b a (canvas px, plain values)
        float px = f[0] / S; var tmp = new Lay[n];
        Parallel.For(0, n, po, k =>
        {
            var g = new Geo(b, p[k * 9], p[k * 9 + 1], p[k * 9 + 2], p[k * 9 + 3], p[k * 9 + 4], kind[k]);
            float x0, y0, x1, y1; g.Box(px, out x0, out y0, out x1, out y1);
            int a0 = Math.Max(0, (int)(x0 / px)), a1 = Math.Min(S - 1, (int)(x1 / px)), b0 = Math.Max(0, (int)(y0 / px)), b1 = Math.Min(S - 1, (int)(y1 / px));
            if (a0 > a1 || b0 > b1) return;
            var l = new Lay { Id = k, Y0 = b0, X0 = a0, H = b1 - b0 + 1, W = a1 - a0 + 1, R = p[k * 9 + 5], G = p[k * 9 + 6], B = p[k * 9 + 7] };
            l.A = new float[l.H * l.W]; l.L = new float[l.H * l.W * 3]; l.T = new float[l.H * l.W];
            float top = 0;
            for (int y = 0; y < l.H; y++) for (int x = 0; x < l.W; x++)
            {
                float dx = (b0 * 0 + a0 + x + 0.5f) * px - g.Cx, dy = (b0 + y + 0.5f) * px - g.Cy;
                float c = Sdf.Dist(b, ref g, dx * g.C + dy * g.S, -dx * g.S + dy * g.C) / px + 0.5f;
                c = c < 0 ? 0 : c > 1 ? 1 : c;
                if (c > top) top = c;
                l.A[y * l.W + x] = c * p[k * 9 + 8];
            }
            if (top > 0.01f) tmp[k] = l;
        });
        foreach (var l in tmp) if (l != null) ls.Add(l);
    }

    float[] Forward(bool store)
    {
        var c = (float[])bg.Clone();
        foreach (var l in ls) for (int y = 0; y < l.H; y++)
        {
            int q = ((l.Y0 + y) * S + l.X0) * 3, k = y * l.W;
            for (int x = 0; x < l.W; x++, q += 3, k++)
            {
                float a = l.A[k];
                if (store) { l.L[k * 3] = c[q]; l.L[k * 3 + 1] = c[q + 1]; l.L[k * 3 + 2] = c[q + 2]; }
                if (a == 0) continue;
                c[q] += a * (l.R - c[q]); c[q + 1] += a * (l.G - c[q + 1]); c[q + 2] += a * (l.B - c[q + 2]);
            }
        }
        return c;
    }

    void Backward()
    {
        var t = new float[S * S];
        for (int i = 0; i < t.Length; i++) t[i] = 1;
        for (int i = ls.Count - 1; i >= 0; i--)
        {
            var l = ls[i];
            for (int y = 0; y < l.H; y++) { int q = (l.Y0 + y) * S + l.X0, k = y * l.W; for (int x = 0; x < l.W; x++, q++, k++) { l.T[k] = t[q]; t[q] *= 1 - l.A[k]; } }
        }
    }

    void Refit(float[] R, int sweeps)
    {
        for (int sw = 0; sw < sweeps; sw++) foreach (var l in ls)
        {
            double den = 0, r = 0, g = 0, b = 0;
            for (int y = 0; y < l.H; y++)
            {
                int q = (l.Y0 + y) * S + l.X0, k = y * l.W;
                for (int x = 0; x < l.W; x++, q++, k++)
                {
                    float w = l.A[k] * l.T[k]; if (w == 0) continue;
                    float z = w * wm[q]; den += z * w; r += z * R[q * 3]; g += z * R[q * 3 + 1]; b += z * R[q * 3 + 2];
                }
            }
            if (den < 1e-6) continue;
            float nr = Clamp(l.R + r / den), ng = Clamp(l.G + g / den), nb = Clamp(l.B + b / den), dr = nr - l.R, dg = ng - l.G, db = nb - l.B;
            if (Math.Max(Math.Abs(dr), Math.Max(Math.Abs(dg), Math.Abs(db))) < 1e-5f) continue;
            l.R = nr; l.G = ng; l.B = nb;
            for (int y = 0; y < l.H; y++)
            {
                int q = ((l.Y0 + y) * S + l.X0) * 3, k = y * l.W;
                for (int x = 0; x < l.W; x++, q += 3, k++) { float w = l.A[k] * l.T[k]; R[q] -= w * dr; R[q + 1] -= w * dg; R[q + 2] -= w * db; }
            }
        }
    }

    static float Clamp(double v) { return v < 0 ? 0 : v > 1 ? 1 : (float)v; }

    float[] Rest()
    {
        var c = Forward(false);
        for (int i = 0; i < c.Length; i++) c[i] = refr[i] - c[i];
        return c;
    }

    public Dictionary<string, Array> Run()
    {
        while (true)
        {
            Backward();
            var R = Rest();
            if (refit) Refit(R, 1);
            Forward(true);
            int n = ls.Count;
            if (n <= keep) break;
            Parallel.For(0, n, po, i =>
            {
                var l = ls[i]; double cost = 0;
                for (int y = 0; y < l.H; y++)
                {
                    int q = (l.Y0 + y) * S + l.X0, k = y * l.W;
                    for (int x = 0; x < l.W; x++, q++, k++)
                    {
                        float w = l.A[k] * l.T[k]; if (w == 0) continue;
                        float dr = w * (l.R - l.L[k * 3]), dg = w * (l.G - l.L[k * 3 + 1]), db = w * (l.B - l.L[k * 3 + 2]);
                        cost += ((2 * R[q * 3] + dr) * dr + (2 * R[q * 3 + 1] + dg) * dg + (2 * R[q * 3 + 2] + db) * db) * wm[q];
                    }
                }
                l.Cost = cost;
            });
            var order = new List<Lay>(ls); order.Sort((p, q) => p.Cost.CompareTo(q.Cost));
            int kk = Math.Max(1, Math.Min(n - keep, (int)(n * frac)));
            var drop = new HashSet<Lay>(); var used = new bool[S * S];
            for (int j = 0; j < order.Count && j < 2 * kk && drop.Count < kk; j++)
            {
                var l = order[j]; bool free = true;          // overlapping removals influence each other: next round
                for (int y = l.Y0; y < l.Y0 + l.H && free; y++) for (int x = l.X0; x < l.X0 + l.W; x++) if (used[y * S + x]) { free = false; break; }
                if (!free) continue;
                for (int y = l.Y0; y < l.Y0 + l.H; y++) for (int x = l.X0; x < l.X0 + l.W; x++) used[y * S + x] = true;
                drop.Add(l);
            }
            ls.RemoveAll(l => drop.Contains(l));
        }
        if (refit) { Backward(); Refit(Rest(), 4); }
        var o = new Dictionary<string, Array>();
        o["id"] = ls.ConvertAll(l => l.Id).ToArray();
        var col = new float[ls.Count * 3];
        for (int i = 0; i < ls.Count; i++) { col[i * 3] = ls[i].R; col[i * 3 + 1] = ls[i].G; col[i * 3 + 2] = ls[i].B; }
        o["col"] = col;
        return o;
    }
}
