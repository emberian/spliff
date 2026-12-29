#![allow(dead_code)]
mod ntt;
mod aligned;
mod transcript;
use ntt::{AjtaiKey,NttTables31,P1,P2};
use aligned::AlignedBuf;
#[no_mangle]
pub unsafe extern "C" fn init_key(n: usize, a:*const u32) -> *mut AjtaiKey {
    let mut k=AjtaiKey{r_col:n,t1:NttTables31::new(P1),t2:NttTables31::new(P2),
       a_ntt1:AlignedBuf::new_zeroed(n*1024),a_ntt2:AlignedBuf::new_zeroed(n*1024)};
    k.a_ntt1.copy_from_slice(std::slice::from_raw_parts(a,n*1024));
    k.a_ntt2.copy_from_slice(std::slice::from_raw_parts(a.add(n*1024),n*1024));
    Box::into_raw(Box::new(k))
}
#[no_mangle]
pub unsafe extern "C" fn rust_commit(k:&AjtaiKey,w:*const u32,out:*mut u32) {
    let m=k.r_col*8;
    let v=k.commit_batch_neon(std::slice::from_raw_parts(w,m*256),m,256,12);
    for (i,c) in v.iter().enumerate(){
       std::ptr::copy_nonoverlapping(c.c1.as_ptr(),out.add(i*2048),1024);
       std::ptr::copy_nonoverlapping(c.c2.as_ptr(),out.add(i*2048+1024),1024);
    }
}
#[no_mangle]
pub unsafe extern "C" fn drop_key(k:*mut AjtaiKey){drop(Box::from_raw(k))}
#[no_mangle]
pub unsafe extern "C" fn rust_folded(k:&AjtaiKey,w:*const i16,out:*mut u32) {
    let m=k.r_col*256;
    let v=k.commit_i16_batch(std::slice::from_raw_parts(w,m*18),m,18,12);
    for (i,c) in v.iter().enumerate(){
       std::ptr::copy_nonoverlapping(c.c1.as_ptr(),out.add(i*2048),1024);
       std::ptr::copy_nonoverlapping(c.c2.as_ptr(),out.add(i*2048+1024),1024);
    }
}
