"""Export actual recorded choices with metric annotations and bitwise replay checks."""
import sys
from evaluate import *
from coral.scene_3d import WALLS, Body, Scene
from coral.config import LOW,HIGH,WALL_THICKNESS,LIFT
from coral.raycast_sensor import camera

def read(p):return json.loads(p.read_bytes())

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

def annotate(trace,preferred):
    scene=decode(trace['initial'])
    trace['initial_bodies']=world(scene)
    trace['recorded_online_sha256']=sha(pack({k:v for k,v in trace.items() if k!='initial_bodies'}))
    last=None
    for j,e in enumerate(trace['steps']):
        e['step']=j
        if e['frame'] is not None:
            last=e['frame']
            p=last['camera']
            q=camera(p['view'])
            p.update(pos=p['origin'],lookat=p['look_at'],fov=p['hfov'],focal_px=q.focal,
                     right_up_forward=q.basis)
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
    assert trace['steps'][-1]['info']['success']
    return trace

def selection():
    def get(stage,seed,reg):
        r=read(OUT/'rows'/f'{stage}_{seed}_{reg}.json')
        return {x['method']:x for x in r if x['sensor']==('nominal' if stage=='chain' else 'structured_patch_5x5')}
    for seed in SPLITS['held']:
        v=get('held',seed,'V')['full']
        b=get('held',seed,'B')['full']
        if (v['success'] and not v['clears'] and b['success'] and b['clears']==1
            and b['first_closed'] and b['clear_reasons']==['closure'] and b['contacts']==[True]):
            assert b['frame0_sha256']==v['frame0_sha256']
            break
    else:raise AssertionError('no matching pair')
    chosen={'V':v,'B-1':b}
    checked=[]
    for seed in SPLITS['chain']:
        group=get('chain',seed,'suite')
        x,y=group['full'],group['no_dag']
        checked.append(dict(seed=seed,full=x['status'],no_dag=y['status'],clears=x['clears'],
                            contacts=x['contacts'],verified=x['second_steps']))
        if (x['success'] and x['clears']==2 and x['contacts']==[True,True] and
            x['second_steps']==1 and x['clear_reasons']==['closure','verified_dependency']):
            if seed==2600000:chosen['B-2-first']=x
            if not y['success']:
                chosen['B-2']=x
                break
    assert 'B-2' in chosen
    if chosen['B-2']==chosen.get('B-2-first'):del chosen['B-2-first']
    return chosen,checked

def export(replay):
    chosen,checked=selection()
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
        annotate(tr,preferred if k=='B-1' else None)
        assert tr['recorded_online_sha256']==chosen[k]['online_sha256']
    for k,tr in traces.items():
        pushes=[e for e in tr['steps'] if 'push' in e]
        if k=='B-1':
            example=pushes[0]['illustrative_blocked_sweep']
            assert example['approach_collision'] and example['corridor']==preferred
        if k.startswith('B-2'):
            assert [e['push']['selected'] for e in pushes]==['clutter_1','clutter_0']
            assert pushes[1]['reason']=='verified_dependency'
    return dict(schema='PERC_DIR-online-v1',config=asdict(SimConfig()),thresholds=TH,p0=m.GRID[0].p0,
        alpha_cert=.05,controller_sha256=sha((OUT/'meas_perception.py').read_bytes()),
        shelf=dict(low_m=LOW,high_m=HIGH,inner_size_m=HIGH-LOW,thickness_m=WALL_THICKNESS,wall_aabbs_m=WALLS),
        conventions=dict(units='m, s; body yaw radians; tool yaw and slope degrees',
            axes='x into bay, y lateral, z up; positions in world frame',
            camera='axial depth [48][64], 0 = missing (restore +inf float32), pixel centers +0.5; horizontal FOV degrees',
            masks='0 miss, 1 wall, 2 clutter, 3 target; raw includes depth dropout; corrupted is sensor output; filtered is clean_surfaces',
            frames='Steps hold pre-action observations. A null frame means no new image; last_view is the most recent index (1-based). Initial frontal image costs zero seconds.',
            clearing='command_m is the observed point; pin face and solver microsteps are replay annotations verified against the recorded end state; B-2 O1=clutter_1, O2=clutter_0.',
            sweep='Open level tool translates start to capture, closes, lifts and withdraws clamped. Blocked sweeps illustrate rejected alternatives, never executed commands.',
            grasps='[yaw_deg,pitch_deg,contact_z_m,jaw_m], zero-based corridor IDs'),
        grasps=GRASPS,selection=dict(pair_lowest_seed=chosen['V']['seed'],pair_same_frontal=True,
             chain_checked=checked,lowest_verified_no_dag_failure=chosen['B-2']['seed']),
        trajectories=traces)

if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('record','replay1','replay2')
    data=export(mode!='record')
    path=OUT/'m1_exact_trajectories.json'
    if mode=='record':save(path,data)
    else:assert pack(data)==path.read_bytes()
    print(mode,sha(pack(data)),data['selection'],flush=True)
