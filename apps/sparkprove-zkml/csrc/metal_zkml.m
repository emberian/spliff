#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <unistd.h>
#include <sys/resource.h>

int64_t spark_peak_rss(void) {
    struct rusage r;
    return getrusage(RUSAGE_SELF, &r)==0 ? r.ru_maxrss : -1;
}

// A CLI process uses a single persistent queue. The verifier never creates it.
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pipelines[7];

int gpu_init(const char *source) {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device || ![device supportsFamily:MTLGPUFamilyMetal4]) return 0;
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion4_0;
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
            options:options error:&error];
        NSArray *names = @[@"commit", @"gram", @"bin1", @"bit_planes", @"weight_planes", @"quadratic", @"fold_bits"];
        for(int i=0;i<7;i++){
            id<MTLFunction> fn = [lib newFunctionWithName:names[i]];
            if (fn) pipelines[i] = [device newComputePipelineStateWithFunction:fn error:&error];
            if (!pipelines[i]) { fprintf(stderr,"%s\n",error.description.UTF8String); return 0; }
        }
        // Packed ring tests and Gram tile indices also assume 32 lanes.
        for(int i=0;i<7;i++) if(pipelines[i].threadExecutionWidth != 32) return 0;
        queue = [device newCommandQueue];
        return queue != nil;
    }
}

int gpu_run(int op, uint32_t x, uint32_t y, const void **data, size_t *sizes, int count, int output) {
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pipelines[op]];
        id<MTLBuffer> result = nil;
        // The dispatch is synchronous. Rust keeps the complete pages
        // alive and the output exclusively borrowed through completion.
        const uintptr_t mask=(uintptr_t)getpagesize()-1;
        for(int i=0;i<count;i++){
            if(i!=output && sizes[i]<=4096){
                [enc setBytes:data[i] length:sizes[i] atIndex:i];
                continue;
            }
            if((((uintptr_t)data[i]|sizes[i])&mask)==0){
                id<MTLBuffer> shared=[device newBufferWithBytesNoCopy:(void *)data[i]
                    length:sizes[i] options:MTLResourceStorageModeShared deallocator:nil];
                if(shared){
                    [enc setBuffer:shared offset:0 atIndex:i];
                    continue;
                }
            }
            id<MTLBuffer> buf = i==output ?
              [device newBufferWithLength:sizes[i] options:MTLResourceStorageModeShared] :
              [device newBufferWithBytes:data[i] length:sizes[i] options:MTLResourceStorageModeShared];
            if (!buf) return 0;
            [enc setBuffer:buf offset:0 atIndex:i];
            if(i==output) result=buf;
        }
        [enc dispatchThreadgroups:MTLSizeMake(x,y,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return 0;
        if(result) memcpy((void *)data[output],result.contents,sizes[output]);
        return 1;
    }
}

// Retain each table for the whole reduction. No CPU/GPU staging copy.
void *gpu_alloc(size_t n, void **ptr) {
    @autoreleasepool {
        id<MTLBuffer> b=[device newBufferWithLength:n options:MTLResourceStorageModeShared];
        *ptr=b.contents;
        return (__bridge_retained void *)b;
    }
}
void gpu_drop(void *b) { CFRelease(b); }
int gpu_round(void *src, void *dst, void *scratch, const void *r, uint32_t n,
              uint32_t fold, uint32_t groups) {
    @autoreleasepool {
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        [enc setComputePipelineState:pipelines[5]];
        [enc setBuffer:(__bridge id<MTLBuffer>)src offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)dst offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)scratch offset:0 atIndex:2];
        [enc setBytes:r length:24 atIndex:3];
        uint32_t shape[]={n,fold};
        [enc setBytes:shape length:8 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        return cmd.status==MTLCommandBufferStatusCompleted;
    }
}
