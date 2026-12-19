import sys
from pathlib import Path
src=Path('../api.py').read_text()
exec(src.split('if len(sys.argv)')[0])
a=next(i for i in call('tools/list',{})['tools'] if i['name']=='fusion_mcp_execute')['inputSchema']['properties']['object']
print(list(a['properties']),a.get('required'))
code=Path(sys.argv[1]).read_text().replace('@DIR@',str(Path('Ta').resolve()))
key=next(k for k in a['properties'] if k in ['script','code','scriptText','scriptContent','sourceCode','pythonCode'])
for i in call('tools/call',dict(name='fusion_mcp_execute',arguments={'featureType':'script','object':{key:code}}))['content']:print(i.get('text','')[:1400])
