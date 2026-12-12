#!/usr/bin/env python3
"""Render a GitHub calendar as a first-order acoustic scattering animation.

Usage: python contribution_wave.py --user AnassH17 --out /tmp/wave
       python contribution_wave.py --demo --out previews
Dependencies: numpy, Pillow. The demo never contacts GitHub.
"""
import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageDraw

PITCH, CELL, PAD = 16, 11, 24
HEIGHT, TOP = 144, 16
SCALE = 2                       # field evaluated on a half-resolution lattice
FRAMES, FRAME_MS = 176, 50
WAVELENGTH, SPEED = 20.0, 130.0 # display pixels, pixels/second (not physical units)
SIGMA = 15.0
RADIUS = 105.0                  # truncate negligible distant echoes for readability

THEMES = {
    'light': dict(bg='#ffffff', empty='#ebedf0', levels=['#c8dff8','#92bce9','#508dcc','#2265ae'], pos='#007fc4', neg='#8965d7'),
    'dark': dict(bg='#0d1117', empty='#161e29', levels=['#18334c','#245277','#3279a9','#51a7d8'], pos='#58dcff', neg='#9b7cfa'),
}
QUERY = '''query($login:String!) { user(login:$login) { contributionsCollection {
  contributionCalendar { weeks { contributionDays { date contributionCount } } }
} } }'''


def fetch_calendar(user):
    token = os.environ.get('GITHUB_TOKEN')
    if not token:
        raise RuntimeError('Set GITHUB_TOKEN, or use --demo for synthetic data.')
    req = Request('https://api.github.com/graphql',
                  data=json.dumps({'query':QUERY,'variables':{'login':user}}).encode(),
                  headers={'Authorization':f'Bearer {token}','Content-Type':'application/json',
                           'User-Agent':'acoustic-contribution-wave'}, method='POST')
    with urlopen(req, timeout=30) as response:
        data = json.load(response)
    if data.get('errors') or not data.get('data', {}).get('user'):
        raise RuntimeError(f'GitHub GraphQL request failed: {data.get("errors", "user not found")}')
    return [w['contributionDays'] for w in data['data']['user']['contributionsCollection']['contributionCalendar']['weeks']]


def demo_calendar():
    rng = np.random.default_rng(17)
    # Deliberately synthetic: a sparse year with clusters of active weeks.
    start = dt.date(2025,12,14)
    weeks = []
    for col in range(53):
        p = .23 + .20*(col>30) + .21*(col>45)
        weeks.append([{'date':str(start+dt.timedelta(days=7*col+row)),
                       'contributionCount':int(rng.integers(1,10)) if rng.random()<p else 0}
                      for row in range(7)])
    return weeks


def rgb(hexcode):
    return np.array([int(hexcode[i:i+2],16) for i in (1,3,5)], dtype=np.float32)


def pulse(q):
    return np.exp(-.5*(q/SIGMA)**2)*np.cos(2*np.pi*q/WAVELENGTH)


def prepare(weeks):
    width = 2*PAD + PITCH*len(weeks)
    cells = []
    for col, week in enumerate(weeks):
        for day in week:
            date = dt.date.fromisoformat(day['date'])
            row = (date.weekday()+1)%7  # Sunday at top, including partial weeks
            x, y = PAD+col*PITCH+PITCH/2, TOP+row*PITCH+PITCH/2
            cells.append((x,y,int(day['contributionCount'])))
    yy, xx = np.mgrid[0:HEIGHT:SCALE, 0:width:SCALE].astype(np.float32)
    echoes = []
    for x,y,n in cells:
        if n <= 0:
            continue
        x0=max(0,int((x-RADIUS)//SCALE)); x1=min(xx.shape[1],math.ceil((x+RADIUS)/SCALE)+1)
        y0=max(0,int((y-RADIUS)//SCALE)); y1=min(xx.shape[0],math.ceil((y+RADIUS)/SCALE)+1)
        sl=(slice(y0,y1),slice(x0,x1))
        r=np.hypot(xx[sl]-x,yy[sl]-y)
        # Bounded illustrative amplitude with 2-D cylindrical spreading.
        a=(.42+.19*np.log1p(n))*np.sqrt(9/(r+9))*np.exp(-r/90)
        a*=np.clip((RADIUS-r)/20,0,1)
        echoes.append((x,sl,r,a.astype(np.float32)))
    return width,cells,xx,echoes


def base_image(width,cells,theme):
    im=Image.new('RGB',(width,HEIGHT),theme['bg']); d=ImageDraw.Draw(im)
    for x,y,n in cells:
        level=min(3,int(np.log2(n))) if n else 0
        color=theme['levels'][level] if n else theme['empty']
        d.rounded_rectangle((x-CELL//2,y-CELL//2,x+CELL//2,y+CELL//2),radius=2,fill=color)
    return np.asarray(im,dtype=np.float32)


def render(weeks,out):
    if not weeks or not any(weeks):
        raise ValueError('Empty contribution calendar')
    out.mkdir(parents=True,exist_ok=True)
    width,cells,xx,echoes=prepare(weeks)
    bases={name:base_image(width,cells,t) for name,t in THEMES.items()}
    colors = {name: (rgb(theme['pos']), rgb(theme['neg'])) for name, theme in THEMES.items()}
    frames={name:[] for name in THEMES}
    start=-4*SIGMA
    # Let the final scatterer ring down before the loop starts again.
    end=width+RADIUS+4*SIGMA
    duration=(end-start)/SPEED
    for k in range(FRAMES):
        t=duration*k/(FRAMES-1)
        front=start+SPEED*t
        field=pulse(front-xx).astype(np.float32)
        for x,sl,r,a in echoes:
            distance=front-x
            if -3*SIGMA<distance<RADIUS+3*SIGMA:
                # Echo packet is centered at r = front - scatterer_x.
                # Causal onset is smooth; no emission before insonification.
                gate=np.clip((distance+3*SIGMA)/(2*SIGMA),0,1)
                field[sl]+=gate*a*pulse(distance-r)
        # Signed pressure -> cyan/blue for compression, violet for rarefaction.
        pressure = np.asarray(
            Image.fromarray(field).resize((width, HEIGHT), Image.Resampling.BILINEAR)
        )[..., None]
        opacity = np.clip(np.abs(pressure), 0, 1) * 0.8
        for name, (positive, negative) in colors.items():
            color = np.where(pressure >= 0, positive, negative)
            base = bases[name]
            pixels = np.rint(base + opacity * (color - base)).astype(np.uint8)
            frames[name].append(Image.fromarray(pixels))

    for name, theme_frames in frames.items():
        path = out / f'contribution-wave-{name}.webp'
        theme_frames[0].save(
            path,
            save_all=True,
            append_images=theme_frames[1:],
            duration=FRAME_MS,
            loop=0,
            quality=85,
        )
        print(f'Wrote {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--user', help='GitHub username to fetch contributions for')
    source.add_argument('--demo', action='store_true', help='Render a synthetic calendar')
    parser.add_argument('--out', required=True, type=Path, help='Directory for both WebP files')
    args = parser.parse_args()
    weeks = demo_calendar() if args.demo else fetch_calendar(args.user)
    render(weeks, args.out)


if __name__ == '__main__':
    main()
