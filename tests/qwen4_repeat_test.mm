#include "smol/engine.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#include <string>

static bool compare(const char *name,const std::vector<float>&a,const std::vector<float>&b,double limit) {
    if (a.size()!=b.size() || a.empty()) {printf("%s shape mismatch %zu %zu\n",name,a.size(),b.size());return false;}
    double e=0,r=0,m=0,rm=0;
    for(size_t i=0;i<a.size();++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return false;
        double d=double(a[i])-b[i]; e+=d*d;r+=double(b[i])*b[i];m=std::max(m,std::abs(d));rm=std::max(rm,std::abs(double(b[i])));
    }
    double nr=std::sqrt(e/std::max(r,1e-30)), mx=m/std::max(rm,1e-15);
    bool pass=nr<=limit && mx<=limit*5;
    printf("%s n=%zu nrms=%.8g max_abs=%.8g normalized_max=%.8g %s\n",name,a.size(),nr,m,mx,pass?"PASS":"FAIL");
    return pass;
}
int main(int argc,char **argv) {
 if(argc!=3) return 2;
 smol::Options opt; opt.model=argv[1];opt.shader_dir=argv[2];opt.n_ctx=16384;opt.cache_mib=2048;opt.mlock=false;
 smol::Engine e;std::string err;
 if(!e.init(opt,err)) {fprintf(stderr,"init: %s\n",err.c_str());return 2;}
 int nv=e.n_vocab(), tok[]={100,101};
 auto copy=[&](const float *p){return std::vector<float>(p,p+nv);};

 bool ok=true;
 e.reset();e.step(tok[0],true);
 smol::StateSnapshot snap;e.save_state(snap);
 auto original=copy(e.step(tok[1],true));
 for(int i=0;i<3;++i) {
   e.restore_state(snap);
   auto restored=copy(e.step(tok[1],true));
   ok &= compare("restore same step",restored,original,1e-6);
 }
 for(int i=0;i<3;++i) {
   e.reset();e.step(tok[0],true);
   auto repeated=copy(e.step(tok[1],true));
   ok &= compare("reset same steps",repeated,original,1e-6);
 }
 return ok?0:1;
}
