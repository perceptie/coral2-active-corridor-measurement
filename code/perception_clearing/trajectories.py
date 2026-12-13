"""Export actual recorded choices with metric annotations and bitwise replay checks."""
import sys
import math
from evaluate import *
from coral.scene_3d import WALLS, Body, Scene
from coral.config import LOW,HIGH,WALL_THICKNESS,LIFT
from coral.raycast_sensor import camera

if not __debug__:
    raise RuntimeError('Run without -O to enforce the experiment checks')

TRACE=OUT/'exact_trajectories.json'
PAIR_SENSOR='structured_patch_5x5'
FAILURE_SEED=2600000

def finite_number(value):
    x=float(value)
    if not math.isfinite(x):raise ValueError(f'Non-finite JSON value: {value}')
    return x

def read(p):
    return json.loads(p.read_bytes(),parse_constant=finite_number,parse_float=finite_number)

def camera_record(view):
    p=camera(view)
    return dict(**asdict(p),pos=p.origin,lookat=p.look_at,fov=p.hfov,
                focal_px=p.focal,right_up_forward=p.basis)

def decode(d):
    return Scene(Body(**d['target']),[Body(**b) for b in d['clutter']],d['regime'],d['retrieved'])

def bodies(scene):
    return {'target':scene.target,**{f'clutter_{j}':b for j,b in enumerate(scene.clutter)}}

def world(scene):
    return {name:dict(**asdict(b),center_m=[b.x,b.y,b.bottom+b.h/2],half_extents_m=[b.hx,b.hy,b.h/2])
            for name,b in bodies(scene).items()}

def ident(obj,group):
    return next(k for k,b in group.items() if b is obj)

def push(e):
    scene=decode(e['scene_before'])
    action=e['action']
    group=bodies(scene)
    output=dict(command_m=action['position'],direction_xy=action['direction'],path=[])
    move=physics._advance
    access=physics._push_access
    def advance(bs,selected,step,angle):
        result=move(bs,selected,step,angle)
        output['path'].append(dict(accepted=result,step_xy_m=step,step_yaw_rad=angle,
            poses_xy_yaw={k:[b.x,b.y,b.yaw] for k,b in group.items()}))
        return result
    def contact(bs,selected,d,z):
        ok=access(bs,selected,d,z)
        r=(selected.hx if selected.kind=='cylinder' else
           min(np.array([selected.hx,selected.hy])/np.maximum(abs(selected.axes()@d),1e-12)))
        output.update(selected=ident(selected,group),accessible=ok,pin_radius_m=.003,
                      face_contact_m=[*(selected.center-d*r),z],
                      pin_center_at_ingress_m=[*(selected.center-d*(r+.003)),z])
        return ok
    with replace_attribute.object(physics,'_advance',advance),replace_attribute.object(physics,'_push_access',contact):
        n,disturbed,*_=physics.execute_clear(scene,action['position'],action['direction'],measure_gt=False)
    assert pack(asdict(scene))==pack(e['scene_after']) and bool(n)==e['info']['contact']
    output.update(displaced_bodies=n,disturbed=disturbed,post_push=world(scene))
    return output

def sweep(scene,anchor,i):
    x,y=anchor
    yaw,pitch,z,jaw=GRASPS[i]
    c,s,t=physics.COS[i],physics.SIN[i],physics.SLOPE[i]
    start=-(x+.12)/c
    def tool_pose(u,lift=0.):return [x+c*u,y+s*u,z-t*u+lift]
    shift=-(scene.target.x-x)*s+(scene.target.y-y)*c
    def parts(clamped):
        out=[]
        for j,(u,v,off,w,h) in enumerate(physics.parts(2*scene.target.hx if clamped else jaw)):
            out.append(dict(name=('finger_positive','finger_negative','palm','wrist')[j],
                    local_center_m=[(u+v)/2,off+(shift if clamped and j<2 else 0.),0.],
                    half_extents_m=[(v-u)/2,w,h]))
        return out
    hit,approach=physics._collisions(scene,x,y)
    occluders=[f'clutter_{l}' for l,b in enumerate(scene.clutter)
               if any(physics._prism_sweep(x,y,b,p)[i] for p in physics.parts())]
    return dict(corridor=i,yaw_deg=yaw,pitch_deg=pitch,opening_m=jaw,anchor_xy_m=anchor,
                x_axis_world=[c,s,0.],y_axis_world=[-s,c,0.],z_axis_world=[0.,0.,1.],
                waypoints_m=dict(start=tool_pose(start),capture=tool_pose(0.),
                                lift=tool_pose(0.,LIFT),withdraw=tool_pose(start,LIFT)),
                open_parts=parts(False),closed_parts=parts(True),
                approach_clutter=occluders,approach_collision=approach[i],
                any_collision=hit[i],capture=physics._capture(scene,x,y)[i],
                feasible=physics.feasible_corridors(scene,anchor)[i])

def annotate(trace,preferred,row):
    assert trace['final_status']==row['status']==trace['steps'][-1]['status']
    assert trace['views']==row['views'] and trace['clears']==row['clears']
    assert trace['verified_second_strokes']==row['second_steps']
    assert trace['frame0_sha256']==row['frame0_sha256']
    for field in ('seed','stage','regime','method','sensor','protocol','sku'):
        assert trace[field]==row[field],field
    scene=decode(trace['initial'])
    trace['initial_bodies']=world(scene)
    trace['recorded_online_sha256']=sha(pack({k:v for k,v in trace.items() if k!='initial_bodies'}))
    last=None
    trace['camera_ids']=[]
    for j,e in enumerate(trace['steps']):
        e['step']=j
        if e['frame'] is not None:
            last=e['frame']
            p=last['camera']
            assert pack(p)==pack(asdict(camera(p['view'])))
            trace['camera_ids'].append(p['view'])
            assert last['view']==len(trace['camera_ids'])
            p.update(camera_record(p['view']))
        e['last_view']=last['view']
        kind=e['action']['action']
        current=decode(e['scene_before'])
        anchor=e['anchor_xy_m']
        if kind=='clear':
            e['push']=push(e)
            if last['closed']:
                # The controller closed a family. Choose a blocked illustration
                # geometrically, never misrepresent it as a commanded grasp.
                indices=last['blocked']
                assert indices and last['valid']==indices
                hits=physics._collisions(current,*anchor)[1]
                ids=[i for i in indices if hits[i]]
                k=preferred if preferred in ids else (ids or indices)[0]
                e['illustrative_blocked_sweep']=sweep(current,anchor,k)
            if e['reason']=='verified_dependency':
                c=np.array(e['action']['position'][:2])
                e['rebind_error_m']=np.linalg.norm(c-e['pending_before'][0])
                assert e['rebind_error_m']<.045 and trace['steps'][j-1]['reason']=='verify_after_clear'
        if kind=='grasp':
            i=e['action']['corridor']
            e['commanded_grasp_sweep']=sweep(current,anchor,i)
            assert i in last['certified'] and bool(e['commanded_grasp_sweep']['feasible'])==e['info']['success']
    assert len(trace['camera_ids'])==row['views'] and trace['camera_ids'][0]==0
    pushes=[e for e in trace['steps'] if 'push' in e]
    assert len(pushes)==row['clears']
    assert [e['info']['contact'] for e in pushes]==row['contacts']
    assert [e['reason'] for e in pushes]==row['clear_reasons']
    end=trace['steps'][-1]
    if row['seed']==FAILURE_SEED:
        assert not row['success'] and end['status']=='aborted' and end['action']['action']=='abort'
        assert not end['scene_after']['retrieved']
    else:
        assert row['success'] and end['info']['success'] and end['scene_after']['retrieved']
    return trace

def selection():
    def get(stage,seed,reg):
        r=read(OUT/'rows'/f'{stage}_{seed}_{reg}.json')
        sensor='nominal' if stage=='chain' else PAIR_SENSOR
        rows=[x for x in r if x['sensor']==sensor and x['protocol']=='B']
        assert len(rows)==len({x['method'] for x in rows})
        expected=SCENE_INDEX[str(seed)]['class_name'] if stage=='chain' else reg
        assert all((x['stage'],x['seed'],x['regime'])==(stage,seed,expected) for x in rows)
        return {x['method']:x for x in rows}
    pairs=[]
    for seed in SPLITS['held']:
        v=get('held',seed,'V')['full']
        b=get('held',seed,'B')['full']
        assert b['frame0_sha256']==v['frame0_sha256']
        if (v['success'] and not v['clears'] and b['success'] and b['clears']==1
            and b['first_closed'] and b['clear_reasons']==['closure'] and b['contacts']==[True]):
            pairs.append((v,b))
    assert pairs,'no matching pair'
    v,b=pairs[0]
    chosen={'V':v,'B-1':b}
    checked=[]
    complete=[]
    for seed in SPLITS['chain']:
        group=get('chain',seed,'suite')
        x,y=group['full'],group['no_dag']
        if seed==FAILURE_SEED:
            assert not x['success'] and x['status']=='aborted'
            failure=x
        checked.append(dict(seed=seed,full=x['status'],no_dag=y['status'],clears=x['clears'],
                            contacts=x['contacts'],verified=x['second_steps'],reasons=x['clear_reasons']))
        if (x['success'] and x['clears']==2 and x['contacts']==[True,True] and
            x['second_steps']==1 and x['clear_reasons']==['closure','verified_dependency']):
            complete.append((x,y))
    assert len(checked)==60 and len(SPLITS['held'])==100 and complete
    chosen['B-2'],control=complete[0]
    assert not control['success']  # Check the contrast after selection.
    chosen['B-2-failure']=failure
    policy=dict(
        order='Ascending seed within each fixed split. Full, protocol B. Illustrations selected after evaluation.',
        pair_rule='First matched 5x5 pair with identical frontal input, V retrieved without clearing and B retrieved after one closure-triggered contact.',
        pair_sensor=PAIR_SENSOR,pair_checked=len(SPLITS['held']),pair_same_frontal=True,
        pair_eligible_seeds=[v['seed'] for v,b in pairs],pair_lowest_seed=chosen['V']['seed'],
        chain_rule='First nominal retrieval with exactly two clears, both in contact, closure then one verified dependency. The no-DAG outcome is reported separately.',
        chain_checked=checked,chain_eligible_seeds=[x['seed'] for x,y in complete],
        chain_lowest_seed=chosen['B-2']['seed'],chain_control_status=control['status'],
        failure_rule='Retain the original first chain seed as a counterexample regardless of later successes.',
        failure_seed=failure['seed'])
    return chosen,policy

def export(replay):
    chosen,policy=selection()
    traces={}
    for name,r in chosen.items():
        stage,seed,reg=r['stage'],r['seed'],r['regime']
        p=OUT/'online'/f'{seed}_{reg}.json'
        if replay:
            scene,sku,reg=load_scene(stage,seed,reg)
            with shape_physics() if stage=='chain' else nullcontext():
                _,tr=episode(stage,scene,sku,reg,seed,r['sensor'],'full','B',{},True)
            assert pack(tr)==p.read_bytes()
            tr=json.loads(pack(tr))
        else:
            tr=read(p)
        assert sha(pack(tr))==r['online_sha256']
        traces[name]=tr
    initial=[traces[k]['steps'][0]['frame'] for k in ('V','B-1')]
    for k in ('camera','depth_m','raw','corrupted','filtered'):
        assert initial[0][k]==initial[1][k]
    preferred=traces['V']['steps'][-1]['action']['corridor']
    assert GRASPS[preferred][0]!=0
    for k,tr in traces.items():
        annotate(tr,preferred if k=='B-1' else None,chosen[k])
        assert tr['recorded_online_sha256']==chosen[k]['online_sha256']
    for k,tr in traces.items():
        pushes=[e for e in tr['steps'] if 'push' in e]
        if k=='B-1':
            example=pushes[0]['illustrative_blocked_sweep']
            assert example['approach_collision'] and example['corridor']==preferred
        if k=='B-2':
            assert [e['push']['selected'] for e in pushes]==['clutter_1','clutter_0']
            assert pushes[1]['reason']=='verified_dependency'
    return dict(schema='CORAL2-online-v2',config=asdict(SimConfig()),thresholds=TH,p0=m.GRID[0].p0,
        alpha_cert=.05,controller_sha256=sha((OUT/'meas_perception.py').read_bytes()),
        shelf=dict(low_m=LOW,high_m=HIGH,inner_size_m=HIGH-LOW,thickness_m=WALL_THICKNESS,wall_aabbs_m=WALLS),
        conventions=dict(units='m, s; body yaw radians; tool yaw and slope degrees',
            axes='x into bay, y lateral, z up; positions in world frame',
            camera='axial depth [48][64], 0 = missing (restore +inf float32), pixel centers +0.5; horizontal FOV degrees',
            masks='0 miss, 1 wall, 2 clutter, 3 target; raw includes depth dropout; corrupted is sensor output; filtered is clean_surfaces',
            frames='Pre-action observations. Null means no new image. frame.view and last_view count observations from 1. camera.view and camera_ids index the 13 poses from 0. The initial frontal image costs zero seconds.',
            clearing='command_m is the observed point; pin face and solver microsteps are replay annotations verified against the recorded end state; B-2 O1=clutter_1, O2=clutter_0.',
            sweep='Open level tool translates start to capture, closes, lifts and withdraws clamped. Blocked sweeps illustrate rejected alternatives, never executed commands.',
            grasps='[yaw_deg,pitch_deg,contact_z_m,jaw_m], zero-based corridor IDs'),
        grasps=GRASPS,cameras=[camera_record(i) for i in range(SimConfig().max_views)],selection=policy,
        trajectories=traces)

if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('record','replay1','replay2')
    data=export(mode!='record')
    if mode=='record':save(TRACE,data)
    else:assert pack(data)==TRACE.read_bytes()
    print(mode,sha(pack(data)),{k:v['seed'] for k,v in data['trajectories'].items()},flush=True)
