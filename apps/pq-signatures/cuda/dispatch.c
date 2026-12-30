#include <limits.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv) {
    char buf[PATH_MAX];
    if (argc != 4) {
        fprintf(stderr, "usage: pq_cuda_verify PROFILE BATCH.public BATCH.proof\n");
        return 2;
    }
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf)-1);
    if (n <= 0 || n >= sizeof(buf)-1) return 2;
    buf[n] = 0;
    char *p = strrchr(buf, '/');
    if (!p || p - buf + 12 >= sizeof(buf)) return 2;
    strcpy(p + 1, strcmp(argv[1], "slh-dsa-64") ? "verify1024" : "verify512");
    execv(buf, argv);
    perror("cannot start verifier");
    return 2;
}
