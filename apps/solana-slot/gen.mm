// Turn each circuit into a straight-line 64-event evaluator. The independent
// verifier keeps its integer DAG and public-only generic bit transpose.
#include "cone.hpp"
int main() {
    puts("#include <stdint.h>\nusing U=uint64_t;");
    for (int tag = 0; tag < TableCount; tag++) {
        Circuit c = makeCircuit(Tbl(tag));
        printf("static void fill%d(const U (*__restrict a)[64],U *__restrict w,U *__restrict v){\n", tag);
        puts("const U t0=0,t1=~U(0);");
        for (int i = 2; i < int(c.nodes.size()); i++) {
            auto p = c.nodes[i];
            printf("const U t%d=", i);
            switch (p.op) {
            case Circuit::Raw:
                printf("a[%d][%d]", p.x, p.y);
                break;
            case Circuit::Carry:
                printf("(t%d & t%d) | ((t%d^t%d)&t%d)", p.x, p.y, p.x, p.y, p.z);
                break;
            default:
                printf("t%d^t%d", p.x, p.y);
                break;
            }
            puts(";");
            if (p.w >= 0)
                printf("w[%d]=t%d;\n", p.w, i);
        }
        for (size_t i = 0; i < c.cone.size(); i++)
            printf("v[%zu]=t%d;\n", i, c.cone[i]);
        puts("}");
    }
    puts("extern void (*const evaluator[])(const U (*)[64],U*,U*) __attribute__((used))={");
    for (int i = 0; i < TableCount; i++)
        printf("fill%d,", i);
    puts("};");
}
