"""Two fixed public prompts for connection testing and a generic grading rubric."""
from pathlib import Path
import json,sys,re
import requests
from import_v013 import put
from deepseek_gateway import BASE,load_config,ConfigError
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/hunan_v016/gateway'
def request(tag,prompt,budget):
    path=OUT/(tag+'.json')
    if path.exists():
        record=json.loads(path.read_text('utf8'))
        assert record['prompt']==prompt
        print('cached',tag,record['usage'])
        return record['answer']
    model,key=load_config()
    if BASE!='https://maas.qianwenaiapi.com/compatible-mode/v1' or model!='deepseek-v4.1-flash-1214':
        raise ConfigError('检查中转地址或模型配置。')
    with requests.Session() as client:
        client.trust_env=False
        body=dict(model=model,messages=[dict(role='user',content=prompt)],stream=False,max_tokens=budget,
                  thinking={'type':'disabled'})
        try:
            res=client.post(BASE+'/chat/completions',headers={'Authorization':'Bearer '+key},json=body,
                            allow_redirects=False,timeout=(8,120))
        except requests.RequestException:
            raise ConfigError('请求连接失败。') from None
        if res.status_code!=200:
            raise ConfigError('中转 HTTP '+str(res.status_code))
        obj=res.json()
    choice=obj['choices'][0]
    answer=choice['message'].get('content') or ''
    actual=obj.get('model','')
    if key in answer or key in actual or not re.fullmatch(r'[\w./:-]{0,140}',actual):
        raise ConfigError('返回元数据异常。')
    usage={k:v for k,v in obj.get('usage',{}).items() if type(v)==int and k in ['prompt_tokens','completion_tokens','total_tokens']}
    print(tag,'requested',model,'returned',actual,'usage',usage,'status',choice['finish_reason'])
    if not answer.strip() or choice['finish_reason']!='stop':
        raise ConfigError('未收到完整文本。')
    record=dict(base=BASE,model=model,returned=actual,usage=usage,answer=answer,prompt=prompt)
    put(path,json.dumps(record,ensure_ascii=False,indent=2))
    return answer
def ping():
    reply=request('ping','只输出整数，不写解释。13×7−8 等于多少？',96)
    if reply.strip()!='83':raise ConfigError('算术连通测试未通过。')
    print('PASS: expected 83 and received 83')
def rubric():
    ping()
    ans=request('rubric','请针对通用的中考数学命题任务，写一份“只输出题干，不要答案”的审核标准，重点是如何判定多输出、少输出、重复和数学可解性，列举容易误判的情况。限250字，不要代码。',520)
    print(ans)
if __name__=='__main__':
    try:{'ping':ping,'rubric':rubric}[sys.argv[1]]()
    except ConfigError as exc:sys.exit(str(exc))
