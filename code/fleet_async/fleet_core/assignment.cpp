#include <algorithm>
#include <limits>
#include <vector>
// Rectangular shortest augmenting path Hungarian algorithm (rows <= columns).
extern "C" void max_assign(int n,int m,const double* weights,int* col) {
    std::vector<double> u(n+1), v(m+1), minv(m+1);
    std::vector<int> p(m+1), predecessor(m+1);
    std::vector<char> used(m+1);
    for (int i=1;i<=n;i++) {
        p[0]=i;
        std::fill(used.begin(),used.end(),false);
        std::fill(minv.begin(),minv.end(),std::numeric_limits<double>::infinity());
        int j0=0;
        do {
            used[j0]=true;
            int i0=p[j0],j1=0;
            double d=std::numeric_limits<double>::infinity();
            for(int j=1;j<=m;j++) if(!used[j]){
                double c=-weights[(i0-1)*m+j-1]-u[i0]-v[j];
                if(c<minv[j]) { minv[j]=c;predecessor[j]=j0; }
                if(minv[j]<d) {d=minv[j];j1=j;}
            }
            for(int j=0;j<=m;j++){
                if(used[j]) {u[p[j]]+=d;v[j]-=d;}
                else minv[j]-=d;
            }
            j0=j1;
        } while(p[j0]);
        do {
            int j1=predecessor[j0];
            p[j0]=p[j1];j0=j1;
        } while(j0);
    }
    for(int j=1;j<=m;j++) if(p[j]) col[p[j]-1]=j-1;
}
