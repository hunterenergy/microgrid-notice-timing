"""Notice prompt construction and parsing used to produce the saved interpretations.

The scheduling experiments read semantic_cache_independent.json and make no API calls.
"""
import json
import re

MODEL = "deepseek-v4-pro-260425"

def rule_parse(notice, scenes):
    text=notice["text"]
    candidates=notice["candidates"]
    # Public fixed grammar. Conservative fallback retains all candidates.
    if any(x in text for x in ["已撤销","不再实施","无设备限制且","无需操作开关"]):
        chosen=["normal"] if "normal" in candidates else candidates
    elif "0.4MW" in text or "400千瓦" in text:
        chosen=[x for x in candidates if x in ("gen_half","gen_early")] if "两个" in text else ["gen_half"]
    elif "仅微燃机" in text:
        chosen=["gen_early"]
    elif "替代先前全部" in text or "此前所写02—06时不再执行" in text:
        chosen=["grid_late"]
    elif "交接确认：采用" in text or "属于隔壁园区" in text or "本调度对象不在其范围内" in text:
        chosen=["grid_early"]
    elif "延长到08:00的建议已否决" in text:
        chosen=["grid_short"]
    else:
        chosen=candidates
    chosen=[x for x in chosen if x in candidates] or candidates
    return {"id":notice["id"],"point":chosen[0],"plausible":chosen,"confidence":1/len(chosen),"parser":"fixed_rule_v1"}

def prompt_for(notice, scenes):
    public={"id":notice["id"],"text":notice["text"],"candidates":[x for x in scenes if x["id"] in notice["candidates"]]}
    return '''你负责解析合成微电网运维通知。只解释文本，不制定调度、不推断隐藏真值。候选目录是本试验已知的有限物理解释全集，每条通知实际只发生一种解释。不要把模型常识、设备成本或你偏好的方案当成文本证据。
请识别通知允许的全部合理解释；对未确认二选一、冲突、条件未满足等保留候选；明确撤销、更新替代、否定和异站指令不算仍生效的事件。即便无法区分，也必须给一个首选point，明确用较低confidence表示无法确定，不要靠添加限制臆造事实。
仅返回JSON：{"id":"原id","point":"候选id","plausible":["全部合理候选id"],"confidence":0到1之间的首选确信度,"evidence":"通知中的原文短引句","reason":"一句解释"}。
以下是文本和候选目录（不含隐藏实际事件、人工标注或调度收益）：\n''' + json.dumps(public,ensure_ascii=False)

def parse(text):
    value=text.strip()
    if value.startswith("```"):
        value=re.sub(r"^```(?:json)?\s*","",value); value=re.sub(r"\s*```$","",value)
    return json.loads(value)
