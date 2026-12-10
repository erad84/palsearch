//! Each graphics card's memory: how much it has, and how much Windows says
//! this process can use on it right now. Windows quietly moves allocations
//! out to main memory when a card is over its budget, which would make the
//! GPU's table lookups many times slower, so the search sizes itself to the
//! budget rather than to the card.

/// What is known about one card's memory, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    /// The card's own memory.
    pub dedicated: Option<u64>,
    /// What Windows says this process can use on the card right now; it
    /// already allows for the desktop, other programs and Windows itself.
    pub budget: Option<u64>,
    /// What this process uses on the card now.
    pub usage: Option<u64>,
}

/// One card as Windows sees it, for reading its memory budget and noticing
/// when the budget changes.
pub struct Card {
    #[cfg(windows)]
    inner: dxgi::Adapter,
}

impl Card {
    /// The card with these PCI vendor and device ids, the `nth` of them if
    /// there are several the same. `None` if Windows can't say.
    pub fn find(vendor: u32, device: u32, nth: usize) -> Option<Card> {
        #[cfg(windows)]
        {
            dxgi::Adapter::find(vendor, device, nth).map(|inner| Card { inner })
        }
        #[cfg(not(windows))]
        {
            let _ = (vendor, device, nth);
            None
        }
    }

    pub fn memory(&self) -> Memory {
        #[cfg(windows)]
        {
            self.inner.memory()
        }
        #[cfg(not(windows))]
        {
            Memory::default()
        }
    }

    /// Whether Windows has signalled a budget change since the last call.
    pub fn budget_changed(&self) -> bool {
        #[cfg(windows)]
        {
            self.inner.budget_changed()
        }
        #[cfg(not(windows))]
        {
            false
        }
    }
}

#[cfg(windows)]
mod dxgi {
    use super::Memory;
    use std::ffi::c_void;

    #[repr(C)]
    struct Guid(u32, u16, u16, [u8; 8]);

    const IID_FACTORY1: Guid = Guid(0x770a_ae78, 0xf26f, 0x4dba, [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87]);
    const IID_ADAPTER3: Guid = Guid(0x6459_67a4, 0x1392, 0x4310, [0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd]);
    /// The card's own memory, as opposed to main memory it shares.
    const SEGMENT_LOCAL: u32 = 0;
    const NOT_FOUND: i32 = 0x887A_0002_u32 as i32;

    #[repr(C)]
    struct AdapterDesc1 {
        description: [u16; 128],
        vendor: u32,
        device: u32,
        subsys: u32,
        revision: u32,
        dedicated_video: usize,
        dedicated_system: usize,
        shared_system: usize,
        luid: [u32; 2],
        flags: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct VideoMemoryInfo {
        budget: u64,
        usage: u64,
        available_for_reservation: u64,
        reservation: u64,
    }

    type Unknown = *mut *const usize;

    extern "system" {
        fn LoadLibraryW(name: *const u16) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
        fn CreateEventW(attributes: *mut c_void, manual_reset: i32, initial: i32, name: *const u16) -> *mut c_void;
        fn WaitForSingleObject(handle: *mut c_void, millis: u32) -> u32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    /// Slot `index` of a COM object's method table.
    unsafe fn method(object: Unknown, index: usize) -> usize {
        unsafe { *(*object).add(index) }
    }

    unsafe fn release(object: Unknown) {
        let release: extern "system" fn(Unknown) -> u32 = unsafe { std::mem::transmute(method(object, 2)) };
        release(object);
    }

    /// An `IDXGIAdapter3` and, if it could be registered, the event Windows
    /// sets when the card's budget changes.
    pub struct Adapter {
        adapter: Unknown,
        event: *mut c_void,
        cookie: Option<u32>,
    }

    // SAFETY: DXGI objects are free-threaded, and an event handle can be
    // waited on from any thread.
    unsafe impl Send for Adapter {}
    unsafe impl Sync for Adapter {}

    impl Adapter {
        pub fn find(vendor: u32, device: u32, nth: usize) -> Option<Adapter> {
            unsafe {
                let name: Vec<u16> = "dxgi.dll\0".encode_utf16().collect();
                let module = LoadLibraryW(name.as_ptr());
                if module.is_null() {
                    return None;
                }
                let create = GetProcAddress(module, c"CreateDXGIFactory1".as_ptr().cast());
                if create.is_null() {
                    return None;
                }
                let create: extern "system" fn(*const Guid, *mut Unknown) -> i32 = std::mem::transmute(create);
                let mut factory: Unknown = std::ptr::null_mut();
                if create(&IID_FACTORY1, &mut factory) < 0 || factory.is_null() {
                    return None;
                }
                // IDXGIFactory1::EnumAdapters1 is method 12.
                let enum_adapters: extern "system" fn(Unknown, u32, *mut Unknown) -> i32 =
                    std::mem::transmute(method(factory, 12));
                let mut seen = 0;
                let mut found = None;
                for index in 0.. {
                    let mut adapter: Unknown = std::ptr::null_mut();
                    let result = enum_adapters(factory, index, &mut adapter);
                    if result == NOT_FOUND || result < 0 || adapter.is_null() {
                        break;
                    }
                    // IDXGIAdapter1::GetDesc1 is method 10.
                    let get_desc: extern "system" fn(Unknown, *mut AdapterDesc1) -> i32 =
                        std::mem::transmute(method(adapter, 10));
                    let mut desc: AdapterDesc1 = std::mem::zeroed();
                    let matches = get_desc(adapter, &mut desc) >= 0 && desc.vendor == vendor && desc.device == device;
                    if matches && seen == nth {
                        found = Some(adapter);
                        break;
                    }
                    seen += usize::from(matches);
                    release(adapter);
                }
                release(factory);
                let adapter1 = found?;
                // IUnknown::QueryInterface for IDXGIAdapter3, which has the budget.
                let query: extern "system" fn(Unknown, *const Guid, *mut Unknown) -> i32 =
                    std::mem::transmute(method(adapter1, 0));
                let mut adapter3: Unknown = std::ptr::null_mut();
                let ok = query(adapter1, &IID_ADAPTER3, &mut adapter3) >= 0 && !adapter3.is_null();
                release(adapter1);
                if !ok {
                    return None;
                }
                let mut card = Adapter { adapter: adapter3, event: std::ptr::null_mut(), cookie: None };
                // IDXGIAdapter3::RegisterVideoMemoryBudgetChangeNotificationEvent is method 16.
                let event = CreateEventW(std::ptr::null_mut(), 0, 0, std::ptr::null());
                if !event.is_null() {
                    let register: extern "system" fn(Unknown, *mut c_void, *mut u32) -> i32 =
                        std::mem::transmute(method(adapter3, 16));
                    let mut cookie = 0u32;
                    if register(adapter3, event, &mut cookie) >= 0 {
                        card.event = event;
                        card.cookie = Some(cookie);
                    } else {
                        CloseHandle(event);
                    }
                }
                Some(card)
            }
        }

        pub fn memory(&self) -> Memory {
            unsafe {
                // IDXGIAdapter1::GetDesc1 (method 10) for the card's size, and
                // IDXGIAdapter3::QueryVideoMemoryInfo (method 14) for the budget.
                let get_desc: extern "system" fn(Unknown, *mut AdapterDesc1) -> i32 =
                    std::mem::transmute(method(self.adapter, 10));
                let mut desc: AdapterDesc1 = std::mem::zeroed();
                let dedicated = (get_desc(self.adapter, &mut desc) >= 0).then_some(desc.dedicated_video as u64);
                let query: extern "system" fn(Unknown, u32, u32, *mut VideoMemoryInfo) -> i32 =
                    std::mem::transmute(method(self.adapter, 14));
                let mut info = VideoMemoryInfo::default();
                let known = query(self.adapter, 0, SEGMENT_LOCAL, &mut info) >= 0 && info.budget > 0;
                Memory {
                    dedicated,
                    budget: known.then_some(info.budget),
                    usage: known.then_some(info.usage),
                }
            }
        }

        pub fn budget_changed(&self) -> bool {
            !self.event.is_null() && unsafe { WaitForSingleObject(self.event, 0) } == 0
        }
    }

    impl Drop for Adapter {
        fn drop(&mut self) {
            unsafe {
                if let Some(cookie) = self.cookie {
                    // IDXGIAdapter3::UnregisterVideoMemoryBudgetChangeNotification is method 17.
                    let unregister: extern "system" fn(Unknown, u32) = std::mem::transmute(method(self.adapter, 17));
                    unregister(self.adapter, cookie);
                }
                if !self.event.is_null() {
                    CloseHandle(self.event);
                }
                release(self.adapter);
            }
        }
    }
}
