"""Verify the matched sample set and export the unresampled joint-protection means."""
import json
from pathlib import Path
from statistics import mean
import sys

source = Path(sys.argv[1])
site = Path(__file__).resolve().parents[2] / 'frontend'
prior = json.loads((site / 'assets/channel/joint/evidence.json').read_text())['samples']
rows = {key:json.loads((source / (key+'.json')).read_text()) for key in prior}
assert len(rows)==len({row['sample'] for row in rows.values()})==3
for key, row in rows.items():
    ref = prior[key]['joint']['direct']
    base = row['originalCAF']
    assert row['resamplingPasses']==0 and row['frames']==80 and row['fps']==25
    assert row['settingsSha256']==ref['settingsSha256'] and row['imageSha256']==ref['imageSha256']
    assert base['audioSha256']==ref['audioSha256'] and base['frameSha256']==ref['frameSha256']
    assert base['sync']==ref['sync'] and base['mouth']==ref['mouth']
    dual = row['dualPath']
    assert dual['audioSha256'] not in (base['audioSha256'], prior[key]['joint']['dual']['audioSha256'])
    for arm in (base,dual):
        assert arm['sync']['confidence']>=0 and arm['mouth']['visible_frames']==80 and arm['mouth']['aperture_span']>=0

summary = {'n':len(rows)}
for method in ('originalCAF','dualPath'):
    summary[method] = {
        'sync':mean(r[method]['sync']['confidence'] for r in rows.values()),
        'span':mean(r[method]['mouth']['aperture_span'] for r in rows.values()),
    }
output=site/'assets/channel/direct/evidence.json'
output.parent.mkdir(exist_ok=True,parents=True)
output.write_text(json.dumps(dict(protocol='Matched protected portrait, original CAF vs pre-transmission dual-path WAV. No resampling. Same Hallo settings and seed; one render per sample and method. Unweighted mean across the three display samples.',samples=rows,average=summary),indent=2,allow_nan=False)+'\n')
(site/'channel-direct.js').write_text('// From assets/channel/direct/evidence.json.\nwindow.CHANNEL_DIRECT = '+json.dumps(summary,indent=2,allow_nan=False)+';\n')
print(summary)
for key,row in rows.items():
    print(key,row['originalCAF']['sync']['confidence'],row['dualPath']['sync']['confidence'],row['originalCAF']['mouth']['aperture_span'],row['dualPath']['mouth']['aperture_span'])
