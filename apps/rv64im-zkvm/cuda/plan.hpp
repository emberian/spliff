#pragma once
// Degree-64 Karatsuba input masks and signed interpolation weights.
namespace paired {
template<class Storage> inline void blockPlan(Storage &plan) {
    for(int j=0;j<729;j++){
        int code=j/27+27*(j%27);
        u64 m=~0ull;
        for(int b=0;b<6;b++,code/=3)
            if(code%3!=2)
                for(int l=0;l<64;l++)
                    if((l>>b&1)!=code%3) m&=~(1ull<<l);
        plan[j]=m;
    }
    for(int k=0;k<24;k++){
        u64 bits=0;
        for(int j=0;j<27;j++){
            int v=k<8?image_plan::basis(j,3,k)-image_plan::basis(j,3,k+8)
                     :image_plan::basis(j,3,k-8);
            require(std::abs(v)<=1,"Karatsuba basis");
            if(v) bits|=1ull<<(j+(v<0?32:0));
        }
        plan[729+k]=bits;
    }
}
}
