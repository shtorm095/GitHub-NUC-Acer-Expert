#include <immintrin.h>
#include "../engine/expert/math.hpp"
#include <cassert>
#include <cstdio>
int main(){
    using namespace ex5;
    for(int best : {-1,1,2}){
        Decision state{};
        for(int i=0;i<8;i++){
            int mode=state.next();
            assert(mode==i%2+1);
            // The first sample is cold. One later outlier must not select CPU.
            state.observe(mode,true,i<2?200:(i<4?90:mode==best?.5:2.));
            if(i<7)assert(state.selected==0);
        }
        assert(state.selected==best);
    }
    Decision state{};
    state.observe(1,false,.01);
    for(int i=0;i<4;i++){assert(state.next()==2);state.observe(2,true,.8);}
    assert(state.selected==2);
    HostBytes host;
    host.fresh(312);
    host.data()[0]=123;
    auto held=host;
    host.assign(312,0);
    assert(held.data()[0]==123 && held.data()!=host.data());
    assert(uintptr_t(host.data())%65536==0);
    puts("PASS CPU/fusion/split winners, cold exclusion, outlier, rejection, immutable input lifetime");
}
