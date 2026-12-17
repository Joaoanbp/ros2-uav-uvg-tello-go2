"""Controlled known-size obstacle world, with an actual RGB-only front sensor."""

import argparse
import copy
import math
from pathlib import Path
import random
import xml.etree.ElementTree as ET

from coverage_plan import add_navigation_arguments, SCENES
from roi_plan import (add_roi_arguments, apply_drawn_mission, distance_to_segment,
                      edges, finite_coordinate, point_inside, region_polygon,
                      validate_polygon)
from yolo_geometry import PILLAR_HEIGHT, PILLAR_RADIUS
from target_perception import HELMET_RADIUS

ROOT = Path(__file__).resolve().parents[1]



def target_position(polygon, pillar_center, home=None, *, rng=None, scene='lying', previous=()):
    """Sample a head position with the entire figure inside the ROI."""
    validate_polygon(polygon)
    rng = rng or random.SystemRandom()
    xmin, xmax = min(p[0] for p in polygon), max(p[0] for p in polygon)
    ymin, ymax = min(p[1] for p in polygon), max(p[1] for p in polygon)
    # Overlapping discs enclose the limbs, with extra clearance for rubble or tree.
    length = {'standing': .1, 'seated': .85}.get(scene, 1.53)
    discs = [(length*i/10, 0., .48 if i < 6 else .30) for i in range(11)]
    if scene == 'occluded':
        discs.append((1.08, 0., .58))
    if scene == 'tree':
        discs.append((.92, .98, .42))
    for _ in range(5000):
        point = (rng.uniform(xmin, xmax), rng.uniform(ymin, ymax))
        if any(math.dist(point, other)<.96 for other in previous):
            continue
        for dx, dy, margin in discs:
            q = (point[0]+dx, point[1]+dy)
            if (not point_inside(q, polygon)
                    or math.dist(q,pillar_center) < PILLAR_RADIUS + margin + .15
                    or (home and math.dist(q,home) < margin + .5)
                    or any(distance_to_segment(q,other,(other[0]+1.53,other[1])) < margin+.48 for other in previous)
                    or min(distance_to_segment(q,a,b) for a,b in edges(polygon)) < margin):
                break
        else:
            return point
    raise ValueError('A ROI não tem espaço livre para esta cena de resgate')


def target_model(position, scene='lying', index=0):
    """Articulated static mannequin. Ground XY is the point beneath its helmet."""
    model = ET.Element('model', name='search_target' if not index else f'search_target_{index}')
    ET.SubElement(model, 'static').text = 'true'
    ET.SubElement(model, 'pose').text = f'{position[0]} {position[1]} 0 0 0 0'
    link = ET.SubElement(model, 'link', name='person')
    shirt, pants, skin, shoes = '.94 .32 .03', '.055 .12 .22', '.72 .42 .25', '.05 .04 .035'

    def part(name, pos, color, radius=None, size=None, end=None):
        pitch = yaw = 0.
        if end is not None:
            length = math.dist(end,pos)
            delta = [b-a for a,b in zip(pos,end)]
            pitch = math.acos(delta[2]/length)
            yaw = math.atan2(delta[1],delta[0])
            pos = [(a+b)/2 for a,b in zip(pos,end)]
        visual = ET.SubElement(link,'visual',name=name)
        ET.SubElement(visual,'pose').text = ' '.join(map(str,(*pos,0,pitch,yaw)))
        geom = ET.SubElement(visual,'geometry')
        if size:
            ET.SubElement(ET.SubElement(geom,'box'),'size').text = ' '.join(map(str,size))
        else:
            shape = ET.SubElement(geom,'cylinder' if end is not None else 'sphere')
            ET.SubElement(shape,'radius').text = str(radius)
            if end is not None:
                ET.SubElement(shape,'length').text = str(length)
        material = ET.SubElement(visual,'material')
        for key in ('ambient','diffuse'):
            ET.SubElement(material,key).text = color+' 1'
        collision = ET.SubElement(link,'collision',name=name+'_collision')
        collision.append(copy.deepcopy(visual.find('pose')))
        collision.append(copy.deepcopy(geom))

    standing, seated = scene=='standing', scene=='seated'
    upright = standing or seated
    z = 1.65 if standing else .91 if seated else .15
    part('helmet', (0,0,z), '.96 .015 .61', HELMET_RADIUS)
    if upright:
        part('face',(.073,0,z-.085),skin,.086)
        part('torso',(0,0,z-.46),shirt,size=(.24,.37,.55))
    else:
        part('torso',(.45,0,.14),shirt,size=(.54,.37,.24))
    part('neck',(0,0,z-.17) if upright else (.16,0,.14),skin,.085)
    for side, sign in [('left',1),('right',-1)]:
        y = sign*.106
        shoulder = (0,sign*.2,z-.265) if upright else (.245,sign*.2,.14)
        elbow = (.035,sign*.285,z-.525) if upright else (.50,sign*.32,.113)
        hand = (.21 if seated else .045,sign*.24,z-.765) if upright else (.77,sign*.275,.087)
        hip = (0,y,z-.74) if upright else (.69,y,.13)
        knee = (0,y,.50) if standing else (.41,y,.13) if seated else (1.09,y,.114)
        foot = (.015,y,.095) if standing else (.85,y,.093) if seated else (1.52,y,.093)
        for name, a,b,r,color in [('sleeve',shoulder,elbow,.073,shirt),('arm',elbow,hand,.055,skin),
                                 ('thigh',hip,knee,.095,pants),('shin',knee,foot,.076,pants)]:
            part(side+name,a,color,r,end=b)
            part(side+name+'Joint',a,color,r)
        part(side+'Hand',hand,skin,.064)
        part(side+'Shoe',(foot[0]+.05,y,.084),shoes,size=(.21,.15,.16))
    if scene=='occluded':
        part('rubble',(1.08,0,.29),'.31 .32 .29',size=(.61,.80,.52))
    elif scene=='tree':
        part('trunk',(.92,.98,0),'.31 .13 .05',.09,end=(.92,.98,.99))
        part('foliage',(.92,.98,.93),'.05 .35 .09',.40)
    return model


def make_world(output, center=(.4, .15), name='test_pillar', *, target_polygon=None, home=None,
               scene="lying", rng=None):
    tree = ET.parse(ROOT / 'simulation/worlds/tello_only.sdf')
    world = tree.getroot().find('world')
    for include in list(world.findall('include')):
        world.remove(include)
    drone = copy.deepcopy(ET.parse(ROOT / 'simulation/models/tello/model.sdf').getroot().find('model'))
    static = drone.find('static')
    if static is None:
        static = ET.SubElement(drone, 'static')
    static.text = 'true'
    ET.SubElement(drone, 'pose').text = '-5 -3 .09 0 0 0'
    front = drone.find(".//sensor[@name='front_camera']")
    front.set('type', 'camera')
    front.find('topic').text = '/tello/camera/front/image'
    world.append(drone)
    pillar = ET.SubElement(world, 'model', name=name)
    ET.SubElement(pillar, 'static').text = 'true'
    ET.SubElement(pillar, 'pose').text = f'{center[0]} {center[1]} 0 0 0 0'
    link = ET.SubElement(pillar, 'link', name='pillar_link')
    collision = ET.SubElement(link, 'collision', name='body')
    ET.SubElement(collision, 'pose').text = f'0 0 {PILLAR_HEIGHT/2} 0 0 0'
    cylinder = ET.SubElement(ET.SubElement(collision, 'geometry'), 'cylinder')
    ET.SubElement(cylinder, 'radius').text = str(PILLAR_RADIUS)
    ET.SubElement(cylinder, 'length').text = str(PILLAR_HEIGHT)
    # Black/orange bands define the appearance of the controlled test object.
    for index in range(9):
        visual = ET.SubElement(link, 'visual', name=f'band_{index}')
        ET.SubElement(visual, 'pose').text = f'0 0 {(index+.5)*PILLAR_HEIGHT/9} 0 0 0'
        geometry = ET.SubElement(ET.SubElement(visual, 'geometry'), 'cylinder')
        ET.SubElement(geometry, 'radius').text = str(PILLAR_RADIUS)
        ET.SubElement(geometry, 'length').text = str(PILLAR_HEIGHT/9)
        material = ET.SubElement(visual, 'material')
        color = '.95 .26 .025 1' if index % 2 == 0 else '.025 .025 .025 1'
        ET.SubElement(material, 'ambient').text = color
        ET.SubElement(material, 'diffuse').text = color
    if target_polygon is not None:
        if scene not in SCENES:
            raise ValueError('Unknown victim scene')
        people = []
        for idx in range(0 if scene=='empty' else 2 if scene=='multiple' else 1):
            pos = target_position(target_polygon, center, home, rng=rng, scene=scene, previous=people)
            people.append(pos)
            world.append(target_model(pos, scene, idx))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree)
    tree.write(output, encoding='unicode', xml_declaration=True)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/tello-yolo-rgb.sdf')
    parser.add_argument('--shape', choices=('circle','star','random','drawn'), default='circle')
    parser.add_argument('--start-x', type=finite_coordinate, default=-7.)
    parser.add_argument('--start-y', type=finite_coordinate, default=-5.)
    add_roi_arguments(parser)
    add_navigation_arguments(parser)
    # The launcher forwards its mission arguments so ROI geometry has one
    # parser. Navigation-only options are consumed by the mission itself.
    args, _ = parser.parse_known_args()
    try:
        if args.shape == 'drawn':
            apply_drawn_mission(args)
            polygon = args.drawn_polygon
        else:
            polygon = region_polygon(args.shape, args.radius, (args.center_x,args.center_y), args.seed)
        minimum = {'standing':2.5,'seated':1.6,'tree':1.9,'occluded':1.1}.get(args.victim_scene,.9)
        if args.victim_scene != 'empty' and args.altitude < minimum:
            raise ValueError(f'Cena {args.victim_scene} exige altitude de pelo menos {minimum} m')
        print(make_world(args.output, target_polygon=polygon, home=(args.start_x,args.start_y),
                         scene=args.victim_scene))
    except ValueError as error:
        parser.error(str(error))
