package th.dicelab.research

import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.*

/** Binary count model per face, exported by research/train.py. No bundled trained model. */
class CountModel private constructor(val version: String, val threshold: Double, val modality: String,
    val qualified: Boolean, val policyId: String, val requiredModalities: Set<String>, private val heads: List<Head>) {
    private fun uses(i: Int) = when(modality) {
        "image_only" -> i<7
        "audio_only" -> i>=7
        else -> true
    }
    data class Head(val mean: DoubleArray, val scale: DoubleArray, val weights: Array<DoubleArray>,
                    val bias: DoubleArray, val classes: IntArray, val temperature: Double)
    fun inDomain(features: DoubleArray): Boolean {
        if(features.size!=Features.names.size || features.any { !it.isFinite() }) return false
        val h=heads[0]
        return features.indices.filter(::uses).all { kotlin.math.abs((features[it]-h.mean[it])/h.scale[it])<=8.0 }
    }
    fun infer(features: DoubleArray): List<Estimate> {
        require(features.size == Features.names.size && features.all { it.isFinite() })
        return heads.mapIndexed { index,h ->
            val logits=DoubleArray(h.classes.size) { k ->
                (h.bias[k] + features.indices.sumOf { j ->
                    h.weights[k][j]*((if(uses(j)) features[j] else 0.0)-h.mean[j])/h.scale[j]
                }) / h.temperature
            }
            val max=logits.maxOrNull()!!
            val exps=DoubleArray(logits.size) { exp(logits[it]-max) }
            val sum=exps.sum()
            val probs=DoubleArray(4)
            h.classes.forEachIndexed { k,c -> probs[c]=exps[k]/sum }
            Estimate(index+1,probs)
        }
    }
    companion object {
        private fun arr(a: JSONArray) = DoubleArray(a.length()) { a.getDouble(it) }.also { require(it.all(Double::isFinite)) }
        fun parse(json: String): CountModel {
            val o=JSONObject(json)
            require(!o.optBoolean("synthetic",true)) { "Synthetic model cannot be used for real observations" }
            require(o.getString("feature_version")==Features.VERSION)
            val names=o.getJSONArray("features")
            require((0 until names.length()).map { names.getString(it) } == Features.names)
            val hs=o.getJSONArray("heads")
            require(hs.length()==6)
            val heads=(0 until 6).map { i ->
                val h=hs.getJSONObject(i)
                val mean=arr(h.getJSONArray("mean")); val scale=arr(h.getJSONArray("scale"))
                val w=h.getJSONArray("weights")
                val weights=Array(w.length()) { arr(w.getJSONArray(it)) }
                val bias=arr(h.getJSONArray("bias"))
                val ca=h.getJSONArray("classes")
                val classes=IntArray(ca.length()) { ca.getInt(it) }
                val temp=h.getDouble("temperature")
                require(mean.size==Features.names.size && scale.size==mean.size && scale.all { it>0 })
                require(classes.contentEquals(intArrayOf(0,1,2,3)) && weights.size==4 && bias.size==4)
                require(weights.all { it.size==mean.size } && temp.isFinite() && temp>0)
                Head(mean,scale,weights,bias,classes,temp)
            }
            val threshold=o.getDouble("threshold")
            require(threshold in 0.0..1.0)
            val modality=o.optString("modality","fusion")
            require(modality in setOf("fusion","image_only","audio_only"))
            val evaluation=o.optJSONObject("evaluation")
            val required=o.optJSONArray("required_modalities")
            val modes=if(required==null) emptySet() else (0 until required.length()).map { required.getString(it) }.toSet()
            require(modes.all { it in setOf("fusion","image_only","audio_only") })
            val policy=o.optString("policy_id","")
            // Screening selects the policy; the final held-out test checks the entire policy once.
            fun passes(metrics: JSONObject?): Boolean {
                val lower=metrics?.optJSONArray("session_bootstrap_95")?.optDouble(0,0.0) ?: 0.0
                return (metrics?.optInt("selected",0) ?: 0)>=30 && lower>91.0/216
            }
            val screened=evaluation?.optJSONArray("screened_modalities")
            val screenedModes=if(screened==null) emptySet() else
                (0 until screened.length()).map { screened.getString(it) }.toSet()
            val qualified=policy.isNotBlank() && modality in modes && modes==screenedModes &&
                evaluation?.optString("policy_id","")==policy &&
                evaluation.optBoolean("deployment_approved",false) &&
                passes(evaluation.optJSONObject("screening")?.optJSONObject(modality)) &&
                passes(evaluation.optJSONObject("routed_test")?.optJSONObject("overall"))
            return CountModel(o.getString("version"),threshold,modality,qualified,policy,modes,heads)
        }
    }
}
