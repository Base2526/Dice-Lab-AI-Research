package th.dicelab.research

import android.content.Context
import android.graphics.*
import android.view.View
import org.json.JSONObject
import kotlin.math.*

class SpectrumView(context: Context, private val audio: AudioEngine, private val filtered: Boolean=true): View(context) {
    private val p=Paint(Paint.ANTI_ALIAS_FLAG)
    private val history=ArrayDeque<FloatArray>()
    override fun onDraw(c: Canvas) {
        val bins=if(filtered) audio.spectrum else audio.rawSpectrum
        if(bins.isNotEmpty()) {
            history.addLast(bins)
            if(history.size>160) history.removeFirst()
        }
        c.drawColor(0xff102332.toInt())
        val rows=bins.size.coerceAtLeast(1)
        val dx=width/160f; val dy=height/rows.toFloat()
        history.forEachIndexed { x,values ->
            values.forEachIndexed { y,v ->
                val a=((ln(v.toDouble()+1e-8)+18)/14).coerceIn(0.0,1.0)
                p.color=Color.rgb((255*a).toInt(),(220*a*a).toInt(),(100+60*a).toInt())
                c.drawRect(x*dx,height-(y+1)*dy,(x+1)*dx+1,height-y*dy+1,p)
            }
        }
        postInvalidateDelayed(50)
    }
}

class AudioDiagnosticsView(context: Context, private val audio: AudioEngine): View(context) {
    private val p=Paint(Paint.ANTI_ALIAS_FLAG)
    override fun onDraw(c: Canvas) {
        c.drawColor(0xff102332.toInt())
        p.textSize=resources.displayMetrics.scaledDensity*12
        p.color=0xffa7c6cb.toInt()
        c.drawText("รูปคลื่นเสียงล่าสุด",12f,p.textSize+5,p)
        val wave=audio.waveform
        p.color=0xff65d8bc.toInt(); p.strokeWidth=2f
        val mid=height*.40f
        if(wave.size>1) for(i in 1 until wave.size) {
            val x0=(i-1)*width/(wave.size-1f); val x1=i*width/(wave.size-1f)
            c.drawLine(x0,mid-wave[i-1]*height*.22f,x1,mid-wave[i]*height*.22f,p)
        }
        p.color=0xffa7c6cb.toInt()
        c.drawText("เหตุการณ์เสียง 3 วินาที · ดิบ / กรอง",12f,height*.65f,p)
        val now=System.nanoTime()
        for(event in audio.liveImpacts) {
            val age=(now-event.ns)/1e9
            if(age !in 0.0..3.0) continue
            val x=((3-age)/3*width).toFloat()
            p.color=if(event.filtered) 0xff65d8bc.toInt() else 0xffffc857.toInt()
            val y=height*if(event.filtered) .91f else .82f
            c.drawCircle(x,y,4f,p)
        }
        if(isAttachedToWindow && isShown) postInvalidateDelayed(100)
    }
}

class ReplayView(context: Context): View(context) {
    private val p=Paint(Paint.ANTI_ALIAS_FLAG)
    private val data=JSONObject(context.assets.open("sim_replay.json").bufferedReader().use { it.readText() })
    private val frames=data.getJSONArray("frames")
    private val frameMs=(data.getDouble("frame_seconds")*1000).toLong()
    private val start=android.os.SystemClock.uptimeMillis()
    private val faces=arrayOf(intArrayOf(0,1,2,3),intArrayOf(4,7,6,5),
        intArrayOf(0,4,5,1),intArrayOf(3,2,6,7),intArrayOf(0,3,7,4),intArrayOf(1,5,6,2))
    private val vertices=arrayOf(doubleArrayOf(-1.0,-1.0,-1.0),doubleArrayOf(1.0,-1.0,-1.0),
        doubleArrayOf(1.0,1.0,-1.0),doubleArrayOf(-1.0,1.0,-1.0),
        doubleArrayOf(-1.0,-1.0,1.0),doubleArrayOf(1.0,-1.0,1.0),
        doubleArrayOf(1.0,1.0,1.0),doubleArrayOf(-1.0,1.0,1.0))
    private data class Poly(val xy: List<Pair<Float,Float>>,val depth: Double,val color: Int)
    private fun project(v: DoubleArray): Pair<Float,Float> {
        val scale=min(width,height)*2.6
        return (width/2+(v[0]+v[1])*.7071*scale).toFloat() to
            (height*.64+((v[0]-v[1])*.4082-v[2]*.8165)*scale).toFloat()
    }
    override fun onDraw(c: Canvas) {
        c.drawColor(0xff102332.toInt())
        p.color=0xff34505c.toInt();p.strokeWidth=1f
        for(i in -5..5) {
            val a=i*.02
            val l=project(doubleArrayOf(a,-.11,0.0));val r=project(doubleArrayOf(a,.11,0.0))
            c.drawLine(l.first,l.second,r.first,r.second,p)
            val u=project(doubleArrayOf(-.11,a,0.0));val v=project(doubleArrayOf(.11,a,0.0))
            c.drawLine(u.first,u.second,v.first,v.second,p)
        }
        val index=(((android.os.SystemClock.uptimeMillis()-start)% (frames.length()*frameMs))/frameMs).toInt()
        val frame=frames.getJSONArray(index)
        val polys=ArrayList<Poly>()
        for(i in 0 until 3) {
            val die=frame.getJSONObject(i);val pos=die.getJSONArray("pos");val rot=die.getJSONArray("rot")
            val points=vertices.map { v ->
                DoubleArray(3) { axis -> pos.getDouble(axis)+.012*(0..2).sumOf { rot.getDouble(axis*3+it)*v[it] } }
            }
            val xy=points.map(::project)
            faces.forEachIndexed { k,f ->
                val depth=f.map { (points[it][0]-points[it][1]+points[it][2]) }.average()
                val light=185+k*9
                polys.add(Poly(f.map { xy[it] },depth,Color.rgb(light,light,light-12)))
            }
        }
        polys.sortedBy { it.depth }.forEach { poly ->
            val path=Path()
            poly.xy.forEachIndexed { i,v -> if(i==0) path.moveTo(v.first,v.second) else path.lineTo(v.first,v.second) }
            path.close();p.style=Paint.Style.FILL;p.color=poly.color;c.drawPath(path,p)
            p.style=Paint.Style.STROKE;p.color=0xff61747a.toInt();p.strokeWidth=1.5f;c.drawPath(path,p)
        }
        p.style=Paint.Style.FILL;p.color=0xffa7c6cb.toInt();p.textSize=32f
        c.drawText("SIMULATION ONLY · ${"%.2f".format(index*frameMs/1000.0)} s",18f,40f,p)
        postInvalidateOnAnimation()
    }
}
