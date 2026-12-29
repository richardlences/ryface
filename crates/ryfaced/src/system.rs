//! Questions to other system services over D-Bus: who is calling (bus daemon), may they
//! do this (polkit), does the user have a session (logind or elogind).

use std::collections::HashMap;
use zbus::zvariant::{OwnedValue, Value};

/// Unix uid of a bus peer.
pub async fn caller_uid(conn: &zbus::Connection, sender: &str) -> zbus::fdo::Result<u32> {
    let proxy = zbus::fdo::DBusProxy::new(conn).await?;
    let name = zbus::names::BusName::try_from(sender)
        .map_err(|e| zbus::fdo::Error::InvalidArgs(e.to_string()))?;
    proxy.get_connection_unix_user(name).await
}

pub async fn polkit_check(conn: &zbus::Connection, sender: &str, action: &str) -> bool {
    // A session-bus caller (development mode) skips polkit, which only runs on the system bus.
    let session_mode =
        conn.unique_name().is_some() && std::env::var_os("RYFACED_SESSION_BUS").is_some();
    if session_mode {
        return true;
    }
    let mut subject_details: HashMap<&str, Value<'_>> = HashMap::new();
    subject_details.insert("name", Value::from(sender));
    let subject = ("system-bus-name", subject_details);
    let details: HashMap<&str, &str> = HashMap::new();
    let reply = conn
        .call_method(
            Some("org.freedesktop.PolicyKit1"),
            "/org/freedesktop/PolicyKit1/Authority",
            Some("org.freedesktop.PolicyKit1.Authority"),
            "CheckAuthorization",
            &(subject, action, details, 1u32, ""),
        )
        .await;
    match reply {
        Ok(m) => match m
            .body()
            .deserialize::<(bool, bool, HashMap<String, String>)>()
        {
            Ok((ok, challenge, details)) => {
                if !ok {
                    eprintln!(
                        "ryfaced: polkit: {action} not authorized for {sender} (challenge={challenge}, {details:?})"
                    );
                }
                ok
            }
            Err(e) => {
                eprintln!("ryfaced: polkit: bad reply: {e}");
                false
            }
        },
        Err(e) => {
            eprintln!("ryfaced: polkit: CheckAuthorization failed: {e}");
            false
        }
    }
}

/// True if `uid` has an active or online session (logind/elogind). Without either
/// service the answer is "no", so `unlock-only` services fail closed.
pub async fn has_session(conn: &zbus::Connection, uid: u32) -> bool {
    // logind always lives on the system bus; reuse `conn` unless serving the dev session bus.
    let owned_sys;
    let bus = if std::env::var_os("RYFACED_SESSION_BUS").is_some() {
        let Ok(c) = zbus::Connection::system().await else {
            return false;
        };
        owned_sys = c;
        &owned_sys
    } else {
        conn
    };
    let reply = bus
        .call_method(
            Some("org.freedesktop.login1"),
            "/org/freedesktop/login1",
            Some("org.freedesktop.login1.Manager"),
            "ListSessions",
            &(),
        )
        .await;
    let Ok(m) = reply else { return false };
    let Ok(sessions) = m
        .body()
        .deserialize::<Vec<(String, u32, String, String, zbus::zvariant::OwnedObjectPath)>>()
    else {
        return false;
    };
    sessions.iter().any(|s| s.1 == uid)
}

/// Reads a string/bool/u32 option from an a{sv} map.
pub fn opt_str(o: &HashMap<String, OwnedValue>, k: &str) -> Option<String> {
    o.get(k)
        .and_then(|v| String::try_from(v.try_clone().ok()?).ok())
}
pub fn opt_bool(o: &HashMap<String, OwnedValue>, k: &str) -> Option<bool> {
    o.get(k).and_then(|v| bool::try_from(v).ok())
}
pub fn opt_u32(o: &HashMap<String, OwnedValue>, k: &str) -> Option<u32> {
    o.get(k).and_then(|v| u32::try_from(v).ok())
}
