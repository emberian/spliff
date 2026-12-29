# Shared x86-64 Linux objects. Keep output local to each backend.
B3 := ../../third_party/blake3
B3OBJ := blake3.o blake3_dispatch.o blake3_portable.o $(patsubst $(B3)/%.S,%.o,$(wildcard $(B3)/*.S))
$(B3OBJ): $(wildcard $(B3)/*.h)
%.o: $(B3)/%.c
	$(CC) $(CPPFLAGS) -O3 $(CFLAGS) -c $< -o $@
%.o: $(B3)/%.S
	$(CC) $(CPPFLAGS) -c $< -o $@
