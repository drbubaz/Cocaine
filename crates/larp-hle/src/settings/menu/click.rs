//! The mouse in the F10 menu: a tab switches page, moving over a row selects it, and
//! a click on it steps its value (left: next, right: back),
//! the same as Enter, an arrow and Enter on the keyboard.

use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_LBUTTON, VK_RBUTTON};

use super::{
    BACK, CONFIRM, CONTROLS_PAGE, LEFT, PAGE_COUNT, RIGHT, State, act_on, control_rows, fov, on_page, overlay,
};
use crate::settings::RUN_OUTPUT;

/// What to do with a press, independent of the menu's state (for tests).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Press {
    Left,
    Right,
}

/// Polls the mouse buttons; on a fresh press over the menu, acts on it.
/// Returns whether the menu changed and needs drawing again.
pub(super) fn click(s: &mut State) -> bool {
    // SAFETY: reads the held bit only, never the press latch.
    let hovered = hover(s);
    let held = unsafe { [GetAsyncKeyState(i32::from(VK_LBUTTON)) < 0, GetAsyncKeyState(i32::from(VK_RBUTTON)) < 0] };
    let before = std::mem::replace(&mut s.menu.mouse_held, held);
    let press = if held[0] && !before[0] {
        Press::Left
    } else if held[1] && !before[1] {
        Press::Right
    } else {
        return hovered;
    };
    if s.menu.rebind.is_some() || s.menu.slider.as_ref().is_some_and(|sl| sl.dragging) {
        return false;
    }
    let output = RUN_OUTPUT.lock().unwrap_or_else(|e| e.into_inner()).size;
    let Some(hit) = fov::cursor().and_then(|p| overlay::menu_hit(output, p)) else {
        return hovered;
    };
    apply(s, hit, press) | hovered
}

/// Selects the row the cursor moves onto, unless a value is being chosen. A cursor at rest
/// leaves the selection to the keys and the pad.
fn hover(s: &mut State) -> bool {
    let Some(at) = fov::cursor() else { return false };
    let moved = match s.menu.mouse_at {
        Some(was) => (at[0] - was[0]).abs() + (at[1] - was[1]).abs() > MOVED,
        None => {
            s.menu.mouse_at = Some(at);
            false
        }
    };
    if !moved {
        return false;
    }
    s.menu.mouse_at = Some(at);
    if s.menu.edit.is_some() || s.menu.rebind.is_some() {
        return false;
    }
    let output = RUN_OUTPUT.lock().unwrap_or_else(|e| e.into_inner()).size;
    match overlay::menu_hit(output, at) {
        Some(overlay::MenuHit::Row(v)) => select(s, v),
        _ => false,
    }
}

/// How far the cursor moves, as a share of the window, before it counts: a table that shakes
/// must not take the selection from the pad.
const MOVED: f32 = 0.002;

fn select(s: &mut State, visible: usize) -> bool {
    let page = s.menu.page;
    let target = s.menu.top[page] + visible;
    // The picture hit may still be the page before, with more rows.
    let rows = if page == CONTROLS_PAGE { control_rows().len() } else { on_page(s, page).len() };
    if target == s.menu.cursor[page] || target >= rows {
        return false;
    }
    s.menu.note = None;
    s.menu.cursor[page] = target;
    true
}

pub(super) fn apply(s: &mut State, hit: overlay::MenuHit, press: Press) -> bool {
    match hit {
        overlay::MenuHit::Slider => false,
        overlay::MenuHit::Tab(i) => {
            if i >= PAGE_COUNT || i == s.menu.page {
                return false;
            }
            if s.menu.edit.is_some() {
                act_on(s, BACK);
            }
            s.menu.note = None;
            s.menu.page = i;
            true
        }
        overlay::MenuHit::Row(v) => {
            let page = s.menu.page;
            let target = s.menu.top[page] + v;
            if target != s.menu.cursor[page] {
                if s.menu.edit.is_some() {
                    act_on(s, BACK);
                }
                return select(s, v);
            }
            // The FOV slider row has its own drag and reset handling.
            if s.menu.slider.as_ref().is_some_and(|sl| sl.row == target) {
                return false;
            }
            let step = match press {
                Press::Left => RIGHT,
                Press::Right => LEFT,
            };
            if s.menu.edit.is_none() {
                act_on(s, CONFIRM);
            }
            if s.menu.edit.is_some() {
                act_on(s, step);
                act_on(s, CONFIRM);
            }
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::menu::{Menu, PICTURE_PAGE};
    use crate::settings::{Opt, file, parse};
    use larp_game::settings::{SETTINGS, Target};

    #[test]
    fn clicks_switch_tabs_select_rows_and_step_the_selected_value() {
        let def = SETTINGS.iter().find(|d| d.target == Target::PanelOpacity).unwrap();
        let path = std::env::temp_dir().join(format!("larp-click-menu-{}.ini", std::process::id()));
        let saved = parse(def, "80%").unwrap();
        let mut s = State {
            path: path.clone(),
            file: file::File::parse("[picture]\n"),
            opts: vec![Opt { def, wanted: saved, running: saved, queued: None, title: None, env: None }],
            menu: Menu { open: true, page: PICTURE_PAGE, ..Menu::default() },
            manager: None,
            live: false,
            applied: false,
        };
        let row = super::super::on_page(&s, PICTURE_PAGE)
            .iter()
            .position(|e| matches!(e, super::super::Entry::Saved(0)))
            .unwrap();

        assert!(apply(&mut s, overlay::MenuHit::Tab(2), Press::Left));
        assert_eq!(s.menu.page, 2);
        assert!(!apply(&mut s, overlay::MenuHit::Tab(2), Press::Left));
        assert!(apply(&mut s, overlay::MenuHit::Tab(PICTURE_PAGE), Press::Left));

        // Moving onto a row selects it.
        s.menu.cursor[PICTURE_PAGE] = row + 1;
        assert!(select(&mut s, row) && !select(&mut s, row));
        assert_eq!(s.menu.cursor[PICTURE_PAGE], row);

        // First click selects, second steps to the next choice and saves it.
        s.menu.cursor[PICTURE_PAGE] = row + 1;
        assert!(apply(&mut s, overlay::MenuHit::Row(row), Press::Left));
        assert_eq!(s.menu.cursor[PICTURE_PAGE], row);
        assert_eq!(s.opts[0].wanted, saved);
        assert!(apply(&mut s, overlay::MenuHit::Row(row), Press::Left));
        assert_eq!(s.menu.edit, None);
        assert_eq!(s.opts[0].wanted, parse(def, "90%").unwrap());
        // A right click steps back.
        assert!(apply(&mut s, overlay::MenuHit::Row(row), Press::Right));
        assert_eq!(s.opts[0].wanted, saved);
        assert!(!apply(&mut s, overlay::MenuHit::Slider, Press::Left));
        let _ = std::fs::remove_file(path);
    }
}
