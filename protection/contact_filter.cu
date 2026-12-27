// Conservative broad filter for indexed float32 triangles. Export retains uncertain pairs at full density. Measurement uses exact CPU predicates.
struct Vec { double x,y,z; };
struct Face { Vec p[3]; int id[3]; };
__device__ Vec diff(Vec a,Vec b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
__device__ int sign4(Vec p, Vec q, Vec u, Vec v){
    Vec a=diff(q,p), b=diff(u,p), c=diff(v,p);
    double r=a.x*b.y*c.z, s=a.y*b.z*c.x, t=a.z*b.x*c.y;
    double h=a.x*b.z*c.y, k=a.y*b.x*c.z, l=a.z*b.y*c.x;
    double d=(r+s+t)-(h+k+l);
    double tol=1.e-12*(fabs(r)+fabs(s)+fabs(t)+fabs(h)+fabs(k)+fabs(l));
    return (d>tol)-(d< -tol);
}
__device__ bool same(int i,const Face& y){
    return i==y.id[0] || i==y.id[1] || i==y.id[2];
}
__device__ bool side(const Face& x,const Face& y,int *d){
    int lo=1, hi=-1;
    for(int j=0;j<3;j++){
        bool common=same(x.id[j],y);
        d[j]=common?0:sign4(y.p[0],y.p[1],y.p[2],x.p[j]);
        if(!common){lo=min(lo,d[j]); hi=max(hi,d[j]);}
    }
    // If all strict on one side, overlap is confined to the indexed simplex.
    return lo>0||hi<0;
}
__device__ bool edges(const Face& x,const Face& y,const int *d){
    for(int i=0;i<3;i++){
        int j=(i+1)%3;
        if(d[i]*d[j]>0)continue;
        bool a=same(x.id[i],y),b=same(x.id[j],y);
        if((a&&b)||(a&&d[j])||(b&&d[i]))continue;
        Vec u=x.p[i],v=x.p[j];
        int e=sign4(u,v,y.p[0],y.p[1]);
        int f=sign4(u,v,y.p[1],y.p[2]);
        if(e*f<0)continue;
        int g=sign4(u,v,y.p[2],y.p[0]);
        if(e*g<0||f*g<0)continue;
        return true;
    }
    return false;
}
// Prove separation in a coordinate projection. A zero sign never proves
// collinearity. The only overlap allowed here is the shared indexed simplex.
struct Point { double x,y; };
__device__ int turn(Point a,Point b,Point c){
    double u=(b.x-a.x)*(c.y-a.y),v=(b.y-a.y)*(c.x-a.x);
    double eps=1.e-12*(fabs(u)+fabs(v));
    return (u-v>eps)-(u-v< -eps);
}
__device__ bool outside(Point p,Point *a,int sign){
    for(int k=0;k<3;k++)if(turn(a[k],a[(k+1)%3],p)*sign<0)return true;
    return false;
}
__device__ bool away(Point a,Point b,Point c,Point d){
    if(fmax(a.x,b.x)<fmin(c.x,d.x)||fmax(a.y,b.y)<fmin(c.y,d.y))return true;
    if(fmax(c.x,d.x)<fmin(a.x,b.x)||fmax(c.y,d.y)<fmin(a.y,b.y))return true;
    return turn(a,b,c)*turn(a,b,d)>0||turn(c,d,a)*turn(c,d,b)>0;
}
__device__ bool rays(Point p, Point a, Point b){
    return turn(p,a,b)!=0||(a.x-p.x)*(b.x-p.x)<0||(a.y-p.y)*(b.y-p.y)<0;
}
__device__ bool separated(const Face& x,const Face& y,int axis){
    Point a[3],b[3];
    for(int i=0;i<3;i++){
        Vec u=x.p[i],v=y.p[i];
        a[i]={axis==0?u.y:u.x,axis==2?u.y:u.z};
        b[i]={axis==0?v.y:v.x,axis==2?v.y:v.z};
    }
    int sx=turn(a[0],a[1],a[2]),sy=turn(b[0],b[1],b[2]);
    if(!sx||!sy)return false;
    for(int i=0;i<3;i++){
        if(!same(x.id[i],y)&&!outside(a[i],b,sy))return false;
        if(!same(y.id[i],x)&&!outside(b[i],a,sx))return false;
    }
    for(int i=0;i<3;i++)for(int j=0;j<3;j++){
        int k=(i+1)%3,l=(j+1)%3;
        bool ac=x.id[i]==y.id[j],ad=x.id[i]==y.id[l];
        bool bc=x.id[k]==y.id[j],bd=x.id[k]==y.id[l];
        if((ac&&bd)||(ad&&bc))continue;
        if(ac||ad){if(!rays(a[i],a[k],b[ac?l:j]))return false;}
        else if(bc||bd){if(!rays(a[k],a[i],b[bc?l:j]))return false;}
        else if(!away(a[i],a[k],b[j],b[l]))return false;
    }
    return true;
}
__device__ bool maybe(const Face& x,const Face& y){
    for(int k=0;k<3;k++){
        double u=1.e300,v=-1.e300,a=u,b=v;
        for(int i=0;i<3;i++){
            double p=k==0?x.p[i].x:(k==1?x.p[i].y:x.p[i].z);
            double q=k==0?y.p[i].x:(k==1?y.p[i].y:y.p[i].z);
            u=fmin(u,p);v=fmax(v,p);a=fmin(a,q);b=fmax(b,q);
        }
        if(a>v||u>b)return false;
    }
    int da[3],db[3];
    if(side(x,y,da)||side(y,x,db))return false;
    if(!edges(x,y,da)&&!edges(y,x,db))return false;
    for(int k=0;k<3;k++)if(separated(x,y,k))return false;
    return true;
}
__device__ void getface(const float *xyz,const int *tri,int base,int dir,int width,Face& f){
    for(int k=0;k<3;k++){
        int t=tri[k];
        int x=t==1?2:((t==3||t==4)?1:0);
        int y=t==2?2:((t==4||t==5)?1:0);
        int id=base+dir*(x+width*y);
        f.id[k]=id;
        f.p[k]={xyz[3*id],xyz[3*id+1],xyz[3*id+2]};
    }
}
extern "C" __global__ void detect(const float* xyz,const int* tri,const unsigned char* count,
    const unsigned char* codes,const int* pairs,int* mask,int n,int cols,int width){
    int row=blockDim.x*blockIdx.x+threadIdx.x;
    if(row>=n)return;
    int a=pairs[2*row],b=pairs[2*row+1];
    int x=codes[a],y=codes[b],m=0;
    int i=a&1,j=b&1;
    int A=2*((a/2/cols+i)*width+(a/2%cols+i));
    int B=2*((b/2/cols+j)*width+(b/2%cols+j));
    for(int u=0;u<count[x];u++){
        Face left;
        getface(xyz,tri+12*x+3*u,A,1-2*i,width,left);
        for(int v=(a==b?u+1:0);v<count[y];v++){
            Face right;
            getface(xyz,tri+12*y+3*v,B,1-2*j,width,right);
            if(maybe(left,right))m|=1<<(4*u+v);
        }
    }
    mask[row]=m;
}
