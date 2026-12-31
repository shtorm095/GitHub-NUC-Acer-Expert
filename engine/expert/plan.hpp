#pragma once
#include <algorithm>
#include <cmath>
namespace ex5 {
// The graph runs attention before this node. The next tile can hide peer time during attention.
struct Plan {
    double attention=0,all_cpu=0,peer_unit=0,fixed=0,overhead=0,overlap=0;
    int cap=8;
    int limit(const unsigned hist[9],int tasks,int tokens,bool piped=false)const{
        if(tokens<(piped?16:32)||all_cpu<=0||peer_unit<=0||fixed<0||!tasks)return 0;
        double window=piped?(overlap>0?overlap:attention):0;
        double best=window+0.95*all_cpu;
        int choice=0;
        for(int k=1;k<=8;k++){
            int sent=0;
            for(int i=1;i<=8;i++)sent+=hist[i]*std::min(i,k);
            if(!sent)continue;
            double local=all_cpu*(tasks-sent)/tasks;
            double remote=peer_unit*sent+fixed;
            // A measured overlap window indicates a live tiled graph.
            // Reserve room for transfer jitter before handing away local work.
            if(piped && overlap>0 && (k>cap || 1.20*remote>0.70*window+local))continue;
            double time=overhead+std::max(window+local,remote);
            if(time<best){best=time;choice=k;}
        }
        return choice;
    }
};
}
