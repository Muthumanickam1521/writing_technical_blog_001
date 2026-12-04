use std::ffi::CString;
use std::os::raw::{c_char, c_int};

unsafe extern "C" {
    fn codon_task_entry(argc: c_int, argv: *const *const c_char) -> c_int;
}

fn main() {
    let args: Vec<CString> = std::env::args()
        .map(|a| CString::new(a).unwrap())
        .collect();
    let argv: Vec<*const c_char> = args.iter().map(|a| a.as_ptr()).collect();

    let code = unsafe { codon_task_entry(argv.len() as c_int, argv.as_ptr()) };
    if code != 0 {
        std::process::exit(code);
    }
}
