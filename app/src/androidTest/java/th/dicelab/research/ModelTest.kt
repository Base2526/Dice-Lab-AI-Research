package th.dicelab.research

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class ModelTest {
    @Test fun modelContractAndUniformOutput() {
        val n=Features.names.size
        val head=JSONObject().apply {
            put("mean",JSONArray(List(n) { 0.0 })); put("scale",JSONArray(List(n) { 1.0 }))
            put("weights",JSONArray(List(4) { JSONArray(List(n) { 0.0 }) }))
            put("bias",JSONArray(List(4) { 0.0 })); put("classes",JSONArray(listOf(0,1,2,3)))
            put("temperature",1.0)
        }
        val json=JSONObject().apply {
            put("version","test"); put("synthetic",false); put("threshold",.65)
            put("feature_version",Features.VERSION); put("features",JSONArray(Features.names))
            put("heads",JSONArray(List(6) { head }))
        }
        val model=CountModel.parse(json.toString())
        val result=model.infer(DoubleArray(n))
        assertEquals(6,result.size)
        assertEquals(.75,result[0].hitProbability,1e-9)
        assertFalse(model.inDomain(DoubleArray(n) { 9.0 }))
        assertFalse(model.qualified)
        val metric=JSONObject().put("selected",50).put("session_bootstrap_95",JSONArray(listOf(.5,.8)))
        val evaluation=JSONObject().put("policy_id","p1").put("deployment_approved",true)
            .put("screened_modalities",JSONArray(listOf("fusion")))
            .put("screening",JSONObject().put("fusion",metric))
            .put("routed_test",JSONObject().put("overall",metric))
        json.put("modality","fusion").put("policy_id","p1")
            .put("required_modalities",JSONArray(listOf("fusion"))).put("evaluation",evaluation)
        assertTrue(CountModel.parse(json.toString()).qualified)
        evaluation.put("policy_id","different")
        assertFalse(CountModel.parse(json.toString()).qualified)
        json.put("synthetic",true)
        try { CountModel.parse(json.toString()); fail("Synthetic model must be rejected") }
        catch(expected: IllegalArgumentException) { }
    }
}
