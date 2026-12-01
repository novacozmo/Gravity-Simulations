using CUDA
using GLMakie
import AcceleratedKernels as AK

CUDA.seed!(83459)

const n=Int32(2^20) #divisible by blockSize
const mTotal=5.0f0
const dpercent=0.75f0
const m=mTotal/n
const G=1.0f0
const dt=0.01f0
const theta=1.0f0
const eps=0.7f0
const tilt=0.0

blockSize=1024
const invTheta2=1/(theta*theta)

pos=CUDA.randn(Float32, n,3)
vel=CUDA.zeros(Float32, n,3)

codes=CUDA.zeros(UInt64, n)
pointers=CuArray(UInt32.(1:n))

idx=1: Int32(div(n,2^14)+1) :n
idxD=1: Int32(div(n,2^14)+1) : Int32(n*dpercent)
idxM=Int32(n*dpercent)+1: Int32(div(n,2^14)+1): n

function posInit!(pos, dpercent, n, tilt)
    i=(blockIdx().x - 1)*blockDim().x + threadIdx().x
    g=2rem(i,2)-1
    dSphereR=20
    sDiskR=9
    twist=5
    if i<n*dpercent
        r=dSphereR*(rand(Float32))
        theta=2pi*rand(Float32)
        phi=acos(2*rand(Float32)-1)
        x=r*sin(phi)*cos(theta)
        y=r*sin(phi)*sin(theta)
        z=r*cos(phi)
    else
        r=sDiskR*rand(Float32) + 0.00001
        b=rand([0,1,1])
        if b==0
            q=rand([0,pi])
            theta=twist*2pi/sDiskR*log(r) + (randn(Float32)*rand([-1,1]))/5
            x=r*cos(theta+q)
            y=r*sin(theta+q)
        else
            theta=2pi*rand(Float32)
            x=r*cos(theta)
            y=r*sin(theta)
        end
        
        z=exp(-(r/sDiskR)^2) *(rand(Float32)-1/2)
        phi=atan(z,x)+tilt
        r2=z*z+x*x
        r=sqrt(r2)
        x=r*cos(phi)
        z=r*sin(phi)
    end

    pos[i,1]=x+40g
    pos[i,2]=y
    pos[i,3]=z
    nothing
end
function velInit!(pos,vel,dpercent,n,dt, tilt, mTotal,G)
    i=(blockIdx().x - 1)*blockDim().x + threadIdx().x
    g=2rem(i,2)-1
    x=pos[i,1]-40g
    y=pos[i,2]
    z=pos[i,3]
    vx0=vel[i,1]
    vy0=vel[i,2]
    vz0=vel[i,3]
    if i<n*dpercent
        r=sqrt(x*x+y*y+z*z)
        v=sqrt(G*mTotal/2(r+3)) *rand(Float32)
        theta=2pi*rand(Float32)
        phi=pi*rand(Float32)
        vx=v*sin(phi)*cos(theta)
        vy=v*sin(phi)*sin(theta)
        vz=v*cos(phi)
    else
        nx=cos(tilt-pi/2)
        ny=0
        nz=sin(tilt-pi/2)

        v2=vx0*vx0+vy0*vy0+vz0*vz0
        v=sqrt(v2)
        r2=x*x+y*y+z*z
        r=sqrt(r2)
        a=v/dt
        s=sqrt(r*a)

        ux=ny*z-nz*y
        uy=nz*x-nx*z
        uz=nx*y-ny*x
        ur2=ux*ux+uy*uy+uz*uz
        ur=1/sqrt(ur2)

        vx=s*ux*ur
        vy=s*uy*ur
        vz=s*uz*ur
    end
    vel[i,1]=vx
    vel[i,2]=vy + g/10
    vel[i,3]=vz
    nothing
end

function splitBy2(x::UInt64)
    x &= 0x1fffff
    x = (x | (x << 32)) & UInt64(0x1f00000000ffff)
    x = (x | (x << 16)) & UInt64(0x1f0000ff0000ff)
    x = (x | (x <<  8)) & UInt64(0x100f00f00f00f00f)
    x = (x | (x <<  4)) & UInt64(0x10c30c30c30c30c3)
    x = (x | (x <<  2)) & UInt64(0x1249249249249249)
    return x
end

function morton(x,y,z)
    xs=splitBy2(x)
    ys=splitBy2(y)
    zs=splitBy2(z)
    m=xs | (ys<<1) | (zs<<2)
    return m
end

function mortonCodeGPU!(pos,codes, mins, maxs)
    i=(blockIdx().x - 1)*blockDim().x + threadIdx().x
    dx=maxs[1]-mins[1]
    dy=maxs[2]-mins[2]
    dz=maxs[3]-mins[3]
    dmax=max(dx,max(dy,dz))
    x1=(pos[i,1]-mins[1])/dmax*Float32(2.0^21-1)
    y1=(pos[i,2]-mins[2])/dmax*Float32(2.0^21-1)
    z1=(pos[i,3]-mins[3])/dmax*Float32(2.0^21-1)
    x=UInt64(floor(x1))
    y=UInt64(floor(y1))
    z=UInt64(floor(z1))
    codes[i]=morton(x, y, z)
    nothing
end


function resetPointers!(pointers)
    i=(blockIdx().x - 1)*blockDim().x + threadIdx().x
    pointers[i]=i
    nothing
end

#TREE CREATION
function binarySearch(L,R,k, codes, n) #find split index
    low=L
    high=R-1
    while low<high
        mid=fld(low+high+1,2)
        if findK(L,mid, codes, n)>k
            low=mid
        else
            high=mid-1
        end
    end
    return low
end

function findK(L,R, codes, n) #find first differing bit
    i=0
    if R<0 || R>=n
        i=-1
    else
        XOR=xor(codes[L+1],codes[R+1])
        if XOR==0
            i=64+findKTieBreaker(L,R, n)
        else
            i=leading_zeros(XOR)
        end
    end
    return i
end

function findKTieBreaker(L,R, n) #find differing bit between the indices
    i=0
    if R<0 || R>=n
        i=-1
    else
        XOR=xor(UInt64(L),UInt64(R))
        if XOR==0
            i=64
        else
            i=leading_zeros(XOR)
        end
    end
    return i
end


#tree node fields
nodeN=2*n-1
nodeParentField=CUDA.zeros(Int32, nodeN)
nodeChildField=CUDA.zeros(Int32, nodeN,2)
nodeABoundField=CUDA.zeros(Float32, nodeN,3) #min x,y
nodeBBoundField=CUDA.zeros(Float32, nodeN,3) #max x,y
nodeMassField=CUDA.zeros(Float32, nodeN)
ready=CUDA.zeros(Int32, nodeN)
nodeNextField=CUDA.zeros(Int32, nodeN)

const NodeCOMWidth = NTuple{4,VecElement{Float32}}
nodeCOMWidth = CuArray{NodeCOMWidth}(undef, nodeN)

function createTree!(nodeParentField, nodeChildField,
                     nodeABoundField, nodeBBoundField, nodeMassField,
                    pos, codes, n, m, pointers, nodeNextField, nodeCOMWidth) #create the binary LVBH tree
    g=(blockIdx().x - 1)*blockDim().x + threadIdx().x
    if g<=2n-1
        if g<=n   #initialize leaves
            i=g
            p=Int(pointers[i])
            nodeABoundField[i,1]=pos[p,1]
            nodeBBoundField[i,1]=pos[p,1]
            nodeABoundField[i,2]=pos[p,2]
            nodeBBoundField[i,2]=pos[p,2]
            nodeABoundField[i,3]=pos[p,3]
            nodeBBoundField[i,3]=pos[p,3]
            nodeMassField[i]=m
            nodeCOMWidth[i]=(VecElement(pos[p,1]),VecElement(pos[p,2]),VecElement(pos[p,3]),VecElement(0.0f32))
            j=i
            if j>=n
                next=0
            else
                if findK(j,j+1,codes,n)>findK(j,j-1,codes,n)
                    next=j+n+1
                else
                    next=j+1
                end
            end
            nodeNextField[i]=next
        else
            if g==n+1
                nodeParentField[g]=0
            end
            i=g-n-1
            #karras 2012 LVBH algorithm
            dp=findK(i,i+1, codes, n)
            dn=findK(i,i-1, codes, n)
            d=1
            if dp-dn<0
                d=-1 
            end 
            deltaMin=findK(i,i-d, codes, n)
            lMax=1
            while findK(i,i+lMax*d, codes, n) > deltaMin
                lMax*=2
            end
            l = 0
            t = lMax
            while t > 1
                t=fld(t,2)
                if findK(i, i+(l+t)*d, codes, n) > deltaMin
                    l+=t
                end
            end
            j=i+l*d
            L=min(i,j)
            R=max(i,j)
            L=max(0,min(i,j))
            R=min(n-1,max(i,j))
            idx=i+n
            gamma=findK(L,R, codes, n)
            split=binarySearch(L,R,gamma, codes, n)
            left=0
            right=0
            if L==split
                left=split
            else
                left=split+n
            end
            if R==split+1
                right=split+1
            else
                right=split+1+n
            end
            nodeChildField[idx+1,1]=left+1
            nodeChildField[idx+1,2]=right+1
            nodeParentField[left+1]=idx+1
            nodeParentField[right+1]=idx+1
            j=R+1
            if j>=n
                next=0
            else
                if findK(j,j+1,codes,n)>findK(j,j-1,codes,n)
                    next=j+n+1
                else
                    next=j+1
                end
            end
            nodeNextField[idx+1]=next
        end
    end
    nothing
end

function accumulateBounds!(nodeABoundField, nodeBBoundField, nodeParentField, nodeMassField, nodeChildField, ready, nodeCOMWidth, invTheta2)
    i=(blockIdx().x - 1)*blockDim().x + threadIdx().x
    p=nodeParentField[i]
    r=1
    while p!=0 && r==1
        CUDA.threadfence()
        r=CUDA.atomic_add!(pointer(ready,p),Int32(1))
        if r==1
            lc=nodeChildField[p,1]
            rc=nodeChildField[p,2]
            lm=nodeMassField[lc]
            rm=nodeMassField[rc]
            m=lm+rm
            nodeMassField[p]=m
            lg = nodeCOMWidth[lc]
            rg = nodeCOMWidth[rc]
            cx=(lm*lg[1].value + rm*rg[1].value)/m
            cy=(lm*lg[2].value + rm*rg[2].value)/m
            cz=(lm*lg[3].value + rm*rg[3].value)/m
            nodeABoundField[p,1]=min(nodeABoundField[lc,1],nodeABoundField[rc,1])
            nodeABoundField[p,2]=min(nodeABoundField[lc,2],nodeABoundField[rc,2])
            nodeABoundField[p,3]=min(nodeABoundField[lc,3],nodeABoundField[rc,3])
            nodeBBoundField[p,1]=max(nodeBBoundField[lc,1],nodeBBoundField[rc,1])
            nodeBBoundField[p,2]=max(nodeBBoundField[lc,2],nodeBBoundField[rc,2])
            nodeBBoundField[p,3]=max(nodeBBoundField[lc,3],nodeBBoundField[rc,3])
            wx=nodeBBoundField[p,1]-nodeABoundField[p,1]
            wy=nodeBBoundField[p,2]-nodeABoundField[p,2]
            wz=nodeBBoundField[p,3]-nodeABoundField[p,3]
            nw=max(wx,max(wy,wz))
            nodeCOMWidth[p]=(VecElement(cx),VecElement(cy),VecElement(cz), VecElement(nw*nw*invTheta2))
        else
            break
        end
        i=p
        p=nodeParentField[i]
    end
    nothing
end

function accelerate!(pos,vel,n,dt,G, eps,pointers,nodeChildField, nodeMassField, nodeNextField, nodeCOMWidth)
    iinv=(blockIdx().x - Int32(1))*blockDim().x + threadIdx().x
    @inbounds begin
    i=pointers[iinv]
    x=pos[i,1]
    y=pos[i,2]
    z=pos[i,3]
    s=n+Int32(1)
    ax=0.0f0
    ay=0.0f0
    az=0.0f0
    while s!=0
        g=nodeCOMWidth[s]
        dx=g[1].value-x
        dy=g[2].value-y
        dz=g[3].value-z
        nw2=g[4].value
        r2=muladd(dx,dx,muladd(dy,dy,dz*dz))
        r2s=muladd(eps,eps,r2)
        if nw2<=r2s
            nm=nodeMassField[s]
            rsinv=CUDA.rsqrt(r2s)
            a=nm*G*rsinv*rsinv*rsinv
            ax+=dx*a
            ay+=dy*a
            az+=dz*a
            s=nodeNextField[s]
        else
            s=nodeChildField[s,1]
        end
    end
    vel[i,1]+=ax*dt
    vel[i,2]+=ay*dt
    vel[i,3]+=az*dt
    end
    nothing
end

function drift!(pos, vel, dt)
    i=(blockIdx().x - 1)*blockDim().x + threadIdx().x
    pos[i,1]+=vel[i,1]*dt/2
    pos[i,2]+=vel[i,2]*dt/2
    pos[i,3]+=vel[i,3]*dt/2
    nothing
end

trds=min(blockSize,n)
blks=cld(n,trds)
trdsNode=min(blockSize,nodeN)
blksNode=cld(nodeN,trdsNode)


function sim()
    @cuda threads=trds blocks=blks drift!(pos,vel,dt)
    #Morton coding and pointers
    mins=minimum(pos, dims=1)
    maxs=maximum(pos, dims=1)  
    @cuda threads=trds blocks=blks mortonCodeGPU!(pos,codes, mins, maxs)
    @cuda threads=trds blocks=blks resetPointers!(pointers)
    AK.sort_by_key!(codes,pointers)
    #Tree creation and accumulation
    fill!(ready,0)
    @cuda threads=trdsNode blocks=blksNode createTree!(nodeParentField,nodeChildField,nodeABoundField,nodeBBoundField,nodeMassField,pos,codes,n,m,pointers,nodeNextField,nodeCOMWidth)
    @cuda threads=trds blocks=blks accumulateBounds!(nodeABoundField,nodeBBoundField,nodeParentField,nodeMassField,nodeChildField,ready,nodeCOMWidth, invTheta2)
    #accelerate
    @cuda threads=trds blocks=blks accelerate!(pos,vel,n,dt,G,eps,pointers,nodeChildField,nodeMassField, nodeNextField, nodeCOMWidth)
    @cuda threads=trds blocks=blks drift!(pos,vel,dt)
    nothing
end

function getpoints(pos, idx)
    p = Array(pos[idx, :])
    @views Point3f.(p[:,1], p[:,2], p[:,3])
end

fig = Figure(size=(900,900), backgroundcolor=:black,figure_padding = 5)
display(fig)
ax = Axis3(fig[1,1],
    backgroundcolor=:black,
    xypanelcolor=:black,
    xzpanelcolor=:black,
    yzpanelcolor=:black,

    xlabel="X",
    ylabel="Y",
    zlabel="Z",

    xlabelcolor=:white,
    ylabelcolor=:white,
    zlabelcolor=:white,

    xlabelsize=22,
    ylabelsize=22,
    zlabelsize=22,

    xticklabelcolor=:white,
    yticklabelcolor=:white,
    zticklabelcolor=:white,
    xticklabelsize=16,
    yticklabelsize=16,
    zticklabelsize=16,

    xgridcolor=(:white, 0.8),
    ygridcolor=(:white, 0.8),
    zgridcolor=(:white, 0.8),

    xspinecolor_1=:white,
    yspinecolor_1=:white,
    zspinecolor_1=:white,

    azimuth=0.25pi,
    elevation=0.2pi
)
d=15
xlims!(ax,-d,d)
ylims!(ax,-d,d)
zlims!(ax,-2d/3,2d/3)
starpoints = Observable(getpoints(pos, idxM))
darkpoints = Observable(getpoints(pos, idxD))
GLMakie.activate!(transparency_weight_scale=10f0)
scatter!(ax, starpoints, color=:white, colorrange=(0.0,1.0),markersize=4,glowcolor = (:cadetblue1, 0.1),glowwidth = 7,transparency = true)
scatter!(ax, darkpoints, color=:navy, colorrange=(0.0,1.0),markersize=3,glowcolor = (:midnightblue, 0.08),glowwidth = 9,transparency = true)

@cuda threads=trds blocks=blks posInit!(pos, dpercent, n, tilt)
sim()
@cuda threads=trds blocks=blks velInit!(pos, vel, dpercent, n, dt, tilt, mTotal,G)
frame=1
t0=time_ns()
t1=0
#sleep(10)
while isopen(fig.scene)
    global frame
    global t0, t1
    if frame%100==0
        t0=time_ns()
    end
    sim()
    CUDA.synchronize()
    starpoints[] = getpoints(pos, idxM)
    darkpoints[] = getpoints(pos, idxD)
    if (frame-99)%100==0
        t1=time_ns()
        println(100*1e9/(t1-t0))
    end
    frame+=1
end

CUDA.@profile begin
    sim()
end
