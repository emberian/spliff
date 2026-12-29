// Compiled into the pinned interpreter. A transaction owns its buffers. During
// execution the local slot also covers nested CPI calls on this worker.
use std::{cell::RefCell, ffi::c_void, ptr::NonNull, rc::Rc, sync::Arc};

unsafe extern "C" {
    fn slot_buffer(bytes: usize, data: *mut *mut u64) -> *mut c_void;
    fn slot_release(handle: *mut c_void);
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct View {
    handle: *mut c_void,
    len: usize,
}

// Fixed-stride rows in shared Metal storage. Never wrap over a live row. The
// first run establishes capacity, subsequent iterations reuse it by tx index.
#[derive(Default)]
pub struct Rows<const N: usize> {
    handle: Option<NonNull<c_void>>,
    data: Option<NonNull<[u64; N]>>,
    len: usize,
    capacity: usize,
}
// Ownership is exclusive. Native consumers borrow the views only during a
// synchronous call, after all interpreter workers have returned their rows.
unsafe impl<const N: usize> Send for Rows<N> {}
unsafe impl<const N: usize> Sync for Rows<N> {}

impl<const N: usize> Drop for Rows<N> {
    fn drop(&mut self) {
        if let Some(h) = self.handle {
            unsafe { slot_release(h.as_ptr()) };
        }
    }
}
impl<const N: usize> Rows<N> {
    #[cold]
    fn grow(&mut self) {
        assert!(N != 0);
        let capacity = self.capacity.checked_mul(2).unwrap().max(1024);
        let bytes = capacity.checked_mul(size_of::<[u64; N]>()).unwrap();
        assert!(bytes <= isize::MAX as usize);
        let mut p = std::ptr::null_mut();
        let handle =
            NonNull::new(unsafe { slot_buffer(bytes, &mut p) }).expect("Metal trace storage");
        let data = NonNull::new(p.cast::<[u64; N]>()).unwrap();
        if let Some(old) = self.data {
            unsafe { std::ptr::copy_nonoverlapping(old.as_ptr(), data.as_ptr(), self.len) };
        }
        *self = Self {
            handle: Some(handle),
            data: Some(data),
            len: self.len,
            capacity,
        };
    }
    #[inline(always)]
    fn push(&mut self, x: [u64; N]) -> usize {
        if self.len == self.capacity {
            self.grow();
        }
        let i = self.len;
        // grow ensures an exclusive allocation for at least len + 1 rows.
        unsafe { self.data.unwrap().as_ptr().add(i).write(x) };
        self.len += 1;
        i
    }
    pub fn rows(&self) -> &[[u64; N]] {
        unsafe {
            std::slice::from_raw_parts(
                self.data.unwrap_or_else(NonNull::dangling).as_ptr(),
                self.len,
            )
        }
    }
    pub fn view(&self) -> View {
        View {
            handle: self.handle.map_or(std::ptr::null_mut(), NonNull::as_ptr),
            len: self.len,
        }
    }
}

#[derive(Default)]
pub struct Trace {
    pub texts: Vec<(usize, u8, Arc<[u8]>)>,
    pub vm: [u64; 4],
    pub arithmetic: Rows<4>,
    pub accesses: Rows<2>,
    pub fetched: Rows<2>,
    pub privileges: Vec<u8>,
}
pub type Recorder = Rc<RefCell<Trace>>;
thread_local! {static LOCAL: Recorder = Recorder::default();}
pub fn start(mut t: Trace) {
    t.texts.clear();
    t.vm = [0; 4];
    t.arithmetic.len = 0;
    t.accesses.len = 0;
    t.fetched.len = 0;
    t.privileges.clear();
    LOCAL.with(|c| c.replace(t));
}
pub fn finish() -> Trace {
    LOCAL.with(|c| c.take())
}
pub fn enter(version: u8, text: &Arc<[u8]>) -> Recorder {
    assert!(version == 0 || version == 3, "unsupported sBPF version");
    let local = LOCAL.with(Rc::clone);
    {
        let mut t = local.borrow_mut();
        t.vm[version as usize] += 1;
        let at = t.fetched.len;
        t.texts.push((at, version, Arc::clone(text)));
        t.accesses.push([0, 0]);
    }
    local
}

#[derive(Debug)]
pub struct Program {
    pub text: Arc<[u8]>,
    pub decoded: Box<[crate::ebpf::Insn]>,
}
pub fn decode(program: &[u8]) -> Program {
    assert!(program.len().is_multiple_of(8));
    let decoded = (0..program.len() / 8)
        .map(|pc| {
            let insn = crate::ebpf::get_insn_unchecked(program, pc);
            assert_eq!(insn.to_array(), program[pc * 8..][..8], "ROM decode");
            insn
        })
        .collect();
    Program {
        text: Arc::from(program),
        decoded,
    }
}
#[inline(always)]
pub fn fetch(local: &Recorder, word: u64, pc: u64, left: u64) -> usize {
    assert!(pc < 1 << 21 && left < (1 << 21) - 1);
    local
        .borrow_mut()
        .fetched
        .push([word, pc | (left << 42) | (1 << 63)])
}
// Use an index across nested calls since a cold allocation can move storage.
// On EXIT or a trap the marker stays set.
#[inline(always)]
pub fn retire(t: &mut Trace, row: usize, next: u64) {
    assert!(next < 1 << 21 && row < t.fetched.len);
    let pc = unsafe { &mut (*t.fetched.data.unwrap().as_ptr().add(row))[1] };
    *pc = (*pc & !(1 << 63)) | (next << 21);
}
#[inline(always)]
pub fn alu(t: &mut Trace, op: u8, x: u64, y: u64, z: u64) {
    t.arithmetic.push([x, y, z, u64::from(op)]);
}
#[inline(always)]
pub fn access(t: &mut Trace, op: u8, value: u64, addr: u64, off: i16) {
    assert!(addr >> 40 == 0);
    t.accesses.push([
        addr | ((off as u16 as u64) << 40) | (u64::from(op) << 56),
        value,
    ]);
}
pub fn barrier() {
    LOCAL.with(|local| {
        local.borrow_mut().accesses.push([0, 0]);
    });
}
pub fn privilege(parent_w: bool, child_w: bool, parent_s: bool, child_s: bool) {
    let flags =
        (parent_w as u8) << 2 | (child_w as u8) << 3 | (parent_s as u8) << 4 | (child_s as u8) << 5;
    LOCAL.with(|local| local.borrow_mut().privileges.push(flags));
}

// Independently derive conditional jump destinations from pre-instruction
// register values. JMP32 compares only the low 32 bits. CALL and EXIT have
// their own VM transitions and are excluded here.
#[inline(always)]
pub fn check_jump(op: u8, x: u64, y: u64, offset: i16, pc: u64, next: u64) {
    if op == 0x85 || op == 0x8d || op == 0x95 {
        return;
    }
    let (a, b, sign) = if op & 7 == 6 {
        (x as u32 as u64, y as u32 as u64, 1u64 << 31)
    } else {
        (x, y, 1u64 << 63)
    };
    let taken = match op >> 4 {
        0 if op == 5 => true,
        1 => a == b,
        2 => a > b,
        3 => a >= b,
        4 => a & b != 0,
        5 => a != b,
        6 => (a ^ sign) > (b ^ sign),
        7 => (a ^ sign) >= (b ^ sign),
        10 => a < b,
        11 => a <= b,
        12 => (a ^ sign) < (b ^ sign),
        13 => (a ^ sign) <= (b ^ sign),
        _ => panic!("invalid jump predicate"),
    };
    let dest = (pc + 1).wrapping_add_signed(if taken { i64::from(offset) } else { 0 });
    assert_eq!(next, dest, "branch comparison");
}
