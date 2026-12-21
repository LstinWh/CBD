"""CBD estimates of the centers, transverse scales and edge gates."""
import torch
from torch import nn
from torch.nn import functional as F

from .model import segment


def unpack(grid):
    return grid.unflatten(1, (4, 3, 4)).permute(0, 4, 5, 1, 2, 3)


def pack(field):
    return field.flatten(3).permute(0, 3, 1, 2)


def layout(h, w, device):
    y = torch.arange(h, device=device)[:, None]
    x = torch.arange(w, device=device)[None, :]
    color = F.one_hot(2-y%2-x%2, 3).float()
    code = F.one_hot(2*(y%2)+x%2, 4).float()
    return color, code


def matching(h, w, masks, device, shift=(0,0)):
    # Within each checkerboard axis, toggling bit 3 toggles both site bits.
    i = torch.arange(h*w*4, device=device)
    r, c, s = i//(4*w), i//4 % w, i%4
    partners = []
    for mask in masks:
        a = ((r+shift[0]) ^ (mask//16))-shift[0]
        b = ((c+shift[1]) ^ (mask%8))-shift[1]
        j = 4*(w*a+b) + (s ^ (3 if mask & 8 else 0))
        partners.append(torch.where((a>=0) & (a<h) & (b>=0) & (b<w), j, i))
    return torch.stack(partners)


def moments(grid):
    """One Gram matrix per crop, pooling over colors and interior pixels."""
    a,b,c,d = F.pixel_shuffle(grid.clamp(0,255),2).chunk(4,1)
    level = .25*(a+b+c+d)
    quc = torch.cat((a-c,b-d,.5*(a+c-b-d)),1)
    hp = quc-F.avg_pool2d(quc,7,1,3,count_include_pad=False)
    dx = .5*(level.roll(-1,3)-level.roll(1,3))
    dy = .5*(level.roll(-1,2)-level.roll(1,2))
    f = torch.cat((dx,dy,hp),1)[...,5:-5,5:-5].reshape(len(grid),5,-1)
    return torch.bmm(f,f.transpose(1,2))/f.size(-1)


def context_from_gram(g):
    # Ridge prevents spurious offsets in flat or nearly 1-D frames.
    gram = g[:,:2,:2]
    ridge = .25+.03*gram.diagonal(dim1=1,dim2=2).sum(1)
    gram = gram+torch.eye(2,device=g.device)*ridge[:,None,None]
    phase = torch.linalg.solve(gram,g[:,:2,2:]).transpose(1,2)
    power = g.diagonal(dim1=1,dim2=2).clamp_min(.001).sqrt()
    residual = (power[:,2:].square()-(phase*g[:,2:,:2]).sum(2)).clamp_min(.001).sqrt()
    return torch.cat((phase.flatten(1).clamp(-1,1)*5,power,residual),1)


class SpatialCB(nn.Module):
    def __init__(self, width=64, depth=4, axes="v", bound=4., masks=(1, 8, 16, 9),
                 pixel=False, light=False, shrink=1., detail=False, phase=False, basis=False,
                 shifts=((0,0),), step=1.):
        super().__init__()
        self.axes, self.bound, self.masks = axes, bound, masks
        self.pixel, self.light, self.shrink = pixel, light, shrink
        self.detail = detail
        self.global_context = phase
        self.basis = basis
        self.shifts, self.step = shifts, step
        if not shifts or not 0 < step <= 1:
            raise ValueError("Expected nonempty shifts and a convex step")
        if basis and not phase:
            raise ValueError("Basis readout requires phase conditioning")
        if phase and not (detail and pixel):
            raise ValueError("Phase conditioning requires detailed pixel features")
        self.dim = 3 if light else 2
        channels = 112 if phase else 80 if detail else 41 if pixel else 64
        layers = [nn.Conv2d(channels, width, 3, padding=1), nn.SiLU()]
        for _ in range(depth-1):
            layers += [nn.Conv2d(width, width, 3, padding=1), nn.SiLU()]
        self.trunk = nn.Sequential(*layers)
        self.read = nn.Conv2d(width, self.dim*(3 if pixel else 12)*(2+len(masks)), 1)
        nn.init.normal_(self.read.weight, std=.006)
        nn.init.zeros_(self.read.bias)
        if basis:
            self.coeff = nn.Conv2d(width,18,1)
            nn.init.zeros_(self.coeff.weight)
            nn.init.zeros_(self.coeff.bias)
        self.register_buffer("variable", torch.tensor([[0,1,1,0],[1,0,0,1.]]).view(2,1,4))
        self.register_buffer("site",torch.eye(4)[[3,1,0,2]].view(4,1,4),persistent=False)

    def prepare(self, raw, grid):
        return context_from_gram(moments(grid))

    def encode(self, raw, base, code, context):
        if self.pixel:
            full = F.pixel_shuffle(pack(base),2)
            a,b,c,d = full.chunk(4,1)
            level = .25*(a+b+c+d)
            v = torch.cat((level,a-c,b-d,.5*(a+c-b-d)),1)
            pad = F.pad(v,(1,1,1,1),mode="reflect")
            dx = v-.5*(pad[:,:,1:-1,:-2]+pad[:,:,1:-1,2:])
            dy = v-.5*(pad[:,:,:-2,1:-1]+pad[:,:,2:,1:-1])
            marker = F.pixel_shuffle(torch.eye(4,device=raw.device).reshape(1,16,1,1).expand(
                len(raw),-1,*raw.shape[-2:]),2)
            color = F.interpolate(code.permute(2,0,1)[None],scale_factor=2).expand(len(raw),-1,-1,-1)
            feats = torch.cat(((level-100)/100,v[:,3:]/3,dx[:,:9],dy[:,:9],
                               dx[:,9:]+dy[:,9:],marker,color),1)
            if self.detail:
                qu = v[:,3:9]
                grad = torch.cat((pad[:,:3,1:-1,2:]-pad[:,:3,1:-1,:-2],
                                  pad[:,:3,2:,1:-1]-pad[:,:3,:-2,1:-1]),1)
                hp = [qu-F.avg_pool2d(qu,k,1,k//2,count_include_pad=False) for k in (3,7,15)]
                cell = F.interpolate(F.avg_pool2d(v[:,:9],2),scale_factor=2)
                centered = qu-qu.unflatten(1,(2,3)).mean(2).repeat_interleave(3,1)
                feats = torch.cat((feats,grad/4,*hp,v[:,:9]-cell,centered),1)
                if self.global_context:
                    gx,gy = (.5*grad).chunk(2,1)
                    coeff = context[:,:6].reshape(len(raw),3,2,1,1,1)/5
                    aligned = (coeff[:,:,0]*gx[:,None]+coeff[:,:,1]*gy[:,None]).flatten(1,2)
                    frame = context[:,:,None,None].expand(-1,-1,*full.shape[-2:])
                    feats = torch.cat((feats,aligned,torch.cat((hp[1],v[:,9:]),1)-aligned,frame),1)
            z = self.trunk(feats.asinh().contiguous(memory_format=torch.channels_last))
            if self.basis:
                field = torch.stack((aligned[:,:6],hp[1],torch.cat((gx+gy,gx-gy),1)),1)
                weights = self.coeff(z).float().unflatten(1,(3,6))
                offset = (field*weights.tanh()).sum(1)
                offset = F.pixel_unshuffle(offset,2).permute(0,2,3,1).unflatten(-1,(2,3,4))
                return z, offset
            return z
        a, b, c, d = base.unbind(3)
        level = .25*(a+b+c+d)
        mean = level.mean(-1)
        neighborhood = F.avg_pool2d(mean.permute(0,3,1,2), 3, 1, 1, count_include_pad=False)
        contrast = raw-raw.mean(1, True)
        parts = (torch.cat((a-c, b-d, .5*(a+c-b-d)), -1).flatten(3)/2,
                 (level-mean[..., None]).flatten(3)/3, (mean-100)/100,
                 (mean-neighborhood.permute(0,2,3,1))/3, contrast.permute(0,2,3,1)/4,
                 code.expand(len(raw),-1,-1,-1), (raw.amax(1)>=255).float()[..., None],
                 (raw.amin(1)<=0).float()[..., None])
        features = torch.cat(parts, -1).asinh()
        return self.trunk(features.permute(0,3,1,2))

    def forward(self, raw, grid, context=None):
        n, _, h, w = grid.shape
        base = unpack(grid).clamp(0,255)
        color, code = layout(h, w, raw.device)
        if self.global_context and context is None:
            context = self.prepare(raw,grid)
        z = self.encode(raw, base, code, context)
        if self.basis:
            z,offset = z
        y = self.read(z).float()
        if self.pixel:
            y = F.pixel_unshuffle(y,2).permute(0,2,3,1).unflatten(-1,(self.dim,3,2+len(self.masks),4)).transpose(-1,-2)
        else:
            y = y.permute(0,2,3,1).unflatten(-1,(self.dim,3,4,2+len(self.masks)))
        center = y[...,0]
        if self.basis:
            center = torch.cat((center[:,:,:,:2]+offset,center[:,:,:,2:]),3)
        m = self.bound*torch.tanh(center/self.bound)
        scale = .08+F.softplus(y[...,1])
        logits = y[...,2:]
        room = 2*torch.minimum(base,255-base)
        room = torch.minimum(room[:,:,:,:2],room[:,:,:,2:]).clamp_max(self.bound)
        if self.axes == "v":
            allowed = self.variable
        elif self.axes in ("both","joint"):
            allowed = self.variable+(1-self.variable)*(1-color[...,None,:,None])
        elif self.axes == "anchor":
            allowed = torch.ones_like(self.variable)
            room = room*(1-.5*(1-self.variable)*color[...,None,:,None])
        else:
            raise ValueError(self.axes)
        radius = room*allowed
        if self.light:
            radius = radius*(.5+.5*color[...,None,:,None]) if self.global_context else radius*.5
            common = .25*room.amin(3,keepdim=True)*(1-color[...,None,:,None])
            radius = torch.cat((radius, common),3)
        d = sum(self.transfer(m, scale, logits, radius, shift) for shift in self.shifts)
        d = d*(self.step/len(self.shifts))
        qu = d[:,:,:,:2]
        pair = .5*torch.cat((qu,-qu),3)
        if self.axes == "anchor":
            pair = pair*(1+self.site.roll(2,0)*color[...,None,:,None]-self.site*color[...,None,:,None])
        pred = base + pair
        if self.light:
            pred = pred + d[:,:,:,2:3]
        return pred, m, scale

    def transfer(self, m, scale, logits, radius, shift=(0,0)):
        n, h, w = m.shape[:3]
        k = len(self.masks)
        partners = matching(h,w,self.masks,m.device,shift)
        def flatten(t):
            return t.transpose(3,5).reshape(n,h*w*4,3*self.dim)
        x, a, r = [flatten(t)[:,None] for t in (m,scale,radius)]
        gates = logits.permute(0,6,1,2,5,4,3).reshape(n,k,-1,3*self.dim)
        paired = torch.stack((x[:,0],a[:,0],r[:,0]),-1)[:,partners]
        y,b,s = paired.unbind(-1)
        other = gates.gather(2, partners[None,:,:,None].expand_as(gates))
        gate = (.5*(gates+other)).sigmoid()
        if self.shrink != 1:
            avg = .5*(a+b)
            a,b = avg+self.shrink*(a-avg),avg+self.shrink*(b-avg)
        cap = segment("ellipse",x,y,a,b)
        if self.global_context:
            reverse = cap.gather(2,partners[None,:,:,None].expand_as(cap))
            cap = torch.sign(cap)*torch.minimum(cap.abs(),reverse.abs())*(cap*reverse<0)
        if self.axes in ("joint","anchor"):
            delta = x-y
            cap = cap.clamp(delta.clamp_max(0),delta.clamp_min(0))
        limit = torch.minimum(r,s)
        d = cap.clamp(-limit,limit)*gate
        d = d.mean(1).reshape(n,h,w,4,3,self.dim).transpose(3,5)
        if self.axes == "both":
            d = .5*d
        return d


class Local(SpatialCB):
    """Matched, independently trained control: no paired transfer."""

    def transfer(self, m, scale, logits, radius, shift=(0, 0)):
        return m.clamp(-radius, radius) * logits.mean(-1).sigmoid()
