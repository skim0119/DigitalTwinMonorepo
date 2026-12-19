import urllib.request as u,json,sys
sid=None
def call(m,p):
 global sid
 h={'Content-Type':'application/json','Accept':'application/json, text/event-stream'}
 if sid:h['Mcp-Session-Id']=sid
 r=u.urlopen(u.Request('http://127.0.0.1:27182/mcp',json.dumps(dict(jsonrpc='2.0',**({} if m.startswith('notifications') else {'id':1}),method=m,params=p)).encode(),h),timeout=100)
 sid=r.headers.get('Mcp-Session-Id',sid)
 if m.startswith('notifications'):return
 a=json.loads(r.read().decode().split('data: ')[-1]);return a.get('result') or print(a)
call('initialize',dict(protocolVersion='2025-03-26',capabilities={},clientInfo=dict(name='CAD',version='1')))
call('notifications/initialized',{})
if len(sys.argv)==1:
 for i in call('tools/list',{})['tools']:print(i['name'],str(i['inputSchema']))
else:
 for i in call('tools/call',dict(name=sys.argv[1],arguments=json.loads(sys.argv[2])))['content']:print(i.get('text',''))
